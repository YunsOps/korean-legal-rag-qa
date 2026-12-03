import os, json, time, math, hashlib, importlib.metadata as md, torch
from unsloth import FastLanguageModel   # 반드시 가장 먼저
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only
from google.colab import drive, userdata
import wandb
drive.mount('/content/drive')

D = "/content/drive/MyDrive/project4_data"        # 공유받은 데이터 폴더 (바로가기)
OUT = "/content/drive/MyDrive/project4_dora_1ep"  # 새 폴더: 기존 project4_dora, project4_dora_wandb를 덮어쓰지 않습니다
os.makedirs(OUT, exist_ok=True)

# ---- 설정 (네 후보가 같은 값을 써야 합니다) ----
SMOKE = False                  # True: 8문항 3스텝 점검용
MAXLEN, SEED = 2048, 3407
EPOCHS, LR, GA, WARMUP = 1, 2e-4, 8, 3          # 1 epoch (총 105스텝), 0.25 epoch마다 저장
BASE = "unsloth/Qwen3-14B-unsloth-bnb-4bit"
BASE_REV = "46105e245750aad3be7fd1d81c21cb03a0e438ed"   # serve_team.py가 고정한 revision (None이면 최신)
INSTR = "다음 지문만 근거로 질문에 답하세요.\n\n[지문]\n{context}\n\n[질문]\n{question}"   # 팀 공통 지시문

# ---- Wandb: 학습 시작 전에 실행을 만들어 두면 Trainer가 이 실행에 loss, 학습률, GPU 사용량을 자동 기록합니다 ----
os.environ["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")   # Colab Secrets에 저장한 키 (코드에 쓰지 않기)
wandb.init(project="korean-legal-rag-qa", name="dora-r16-sft-1ep" + ("-smoke" if SMOKE else ""),
           config=dict(method="DoRA", base_model=BASE, base_revision=BASE_REV, lora_r=16, lora_alpha=16, use_dora=True,
                       learning_rate=LR, grad_accum=GA, max_length=MAXLEN, epochs=EPOCHS, seed=SEED, warmup_steps=WARMUP))

model, tok = FastLanguageModel.from_pretrained(
    model_name=BASE, revision=BASE_REV, max_seq_length=MAXLEN, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16, use_dora=True, random_state=SEED)

def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]
train = load(f"{D}/train.jsonl")
if SMOKE:
    train = train[:8]

def to_text(r):
    msgs = [{"role": "user", "content": INSTR.format(context=r["context"], question=r["question"])},
            {"role": "assistant", "content": r["answer"]}]
    return tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)

ds = Dataset.from_dict({"text": [to_text(r) for r in train]})
lens = [len(tok(t)["input_ids"]) for t in ds["text"]]
assert max(lens) <= MAXLEN, f"MAXLEN {MAXLEN}을 넘는 문항이 있습니다 (최대 {max(lens)})"
print(f"문항 {len(ds)} | 최대 {max(lens)}토큰 | 합계 {sum(lens):,}토큰 | 어림 시간(DoRA 217토큰/초) {sum(lens)/217/60:.0f}분/epoch")

CK = f"{OUT}/ckpt_smoke" if SMOKE else f"{OUT}/ckpt"
args = SFTConfig(
    output_dir=CK, dataset_text_field="text", max_length=MAXLEN, packing=False,
    per_device_train_batch_size=1, gradient_accumulation_steps=GA,
    learning_rate=LR, num_train_epochs=EPOCHS, max_steps=3 if SMOKE else -1,
    warmup_steps=WARMUP, lr_scheduler_type="linear", optim="adamw_8bit", bf16=True,
    logging_steps=1, save_strategy="steps", save_steps=27, save_total_limit=None,   # 27스텝 = 약 0.25 epoch → 체크포인트 27, 54, 81, 105(끝)를 모두 보관
    
    seed=SEED, report_to="wandb", run_name="dora-r16-sft-1ep")
trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds, args=args)
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n<think>\n\n</think>\n\n")

# ---- SFT 사전 점검 (발제문): 대화 형식 토큰, 학습 대상 토큰 > 0, 답변이 잘리지 않았는지 ----
print("\n[샘플 1 입력 앞부분]\n", ds[0]["text"][:300].replace("\n", "\\n"))
tds = trainer.train_dataset
assert "labels" in tds.column_names, f"labels 컬럼이 없습니다 (컬럼: {tds.column_names}). 이 출력을 붙여 주세요"
im_end = tok.convert_tokens_to_ids("<|im_end|>")
n_train, bad_end, bad_text = [], 0, 0
for i in range(len(tds)):
    lab = [t for t in tds[i]["labels"] if t != -100]
    n_train.append(len(lab))
    if im_end not in lab[-2:]: bad_end += 1
    if train[i]["answer"].strip() not in tok.decode(lab): bad_text += 1
print("\n[샘플 1 학습 대상 토큰 디코딩]\n", tok.decode([t for t in tds[0]["labels"] if t != -100]))
print(f"학습 대상 토큰: 최소 {min(n_train)}, 평균 {sum(n_train)//len(n_train)}, 최대 {max(n_train)}")
print(f"답변 끝(<|im_end|>) 누락 {bad_end}건 | 정답 문장이 학습 대상에 온전히 없는 문항 {bad_text}건")
assert min(n_train) > 0, "학습 대상 토큰이 0인 문항이 있습니다"
assert bad_end == 0, "답변이 잘렸거나 마스킹 경계가 틀린 문항이 있습니다"
if bad_text: print("경고: 정답 문장 불일치 문항이 있습니다. 위 디코딩 결과를 확인하세요")

# ---- 학습 (체크포인트가 있으면 이어서) ----
last = None
if os.path.isdir(CK):
    cks = [d for d in os.listdir(CK) if d.startswith("checkpoint-")]
    if cks:
        last = f"{CK}/" + max(cks, key=lambda x: int(x.split("-")[1]))
print("\n이어서 학습할 체크포인트:", last)
t0 = time.time()
torch.cuda.reset_peak_memory_stats()
trainer.train(resume_from_checkpoint=last)
minutes = (time.time() - t0) / 60
peak_alloc = torch.cuda.max_memory_allocated() / 2**30      # 본 학습 중 최대 VRAM (GiB)
peak_resv = torch.cuda.max_memory_reserved() / 2**30

# ---- 학습 점검과 저장 ----
hist = [h for h in trainer.state.log_history if "loss" in h]
losses = [h["loss"] for h in hist]
assert losses and all(math.isfinite(x) for x in losses), "loss가 NaN이거나 기록이 없습니다"
final = f"{OUT}/adapter_dora_smoke" if SMOKE else f"{OUT}/adapter_dora"
model.save_pretrained(final)
tok.save_pretrained(final)     # 제출용 tokenizer.json과 chat_template.jinja는 튜터가 지정한 파일로 바꿉니다
acfg = json.load(open(f"{final}/adapter_config.json"))

summary = dict(
    method="DoRA", base_model=BASE, base_revision=BASE_REV, lora_r=acfg.get("r"), lora_alpha=acfg.get("lora_alpha"),
    use_dora=acfg.get("use_dora"), learning_rate=LR, per_device_batch=1, grad_accum=GA, max_length=MAXLEN,
    epochs=EPOCHS, warmup_steps=WARMUP, optimizer="adamw_8bit", seed=SEED, instr=INSTR,
    n_train=len(ds), train_tokens=sum(lens), trainable_tokens_per_sample_mean=sum(n_train) // len(n_train),
    global_step=trainer.state.global_step, first_loss=losses[0], last_loss=losses[-1], minutes=round(minutes, 1),
    data_sha256={fn: hashlib.sha256(open(f"{D}/{fn}", "rb").read()).hexdigest()[:16] for fn in ["train.jsonl", "final_eval.jsonl"]},
    versions={p: md.version(p) for p in ["unsloth", "peft", "trl", "transformers", "torch", "bitsandbytes"]},
    peak_vram_allocated_gib=round(peak_alloc, 2), peak_vram_reserved_gib=round(peak_resv, 2),
    adapter_dir=final, checkpoint_dir=CK, loss_history=losses)
json.dump(summary, open(f"{OUT}/train_summary{'_smoke' if SMOKE else ''}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

print("\n===== 12/3 보고용 =====")
print("모델명:", BASE, "| revision:", BASE_REV[:8] if BASE_REV else None, "| 방식: DoRA r=%s alpha=%s use_dora=%s" % (acfg.get("r"), acfg.get("lora_alpha"), acfg.get("use_dora")))
print(f"문항 수: {len(ds)} | 스텝: {trainer.state.global_step} | loss: {losses[0]:.4f} → {losses[-1]:.4f} | 시간 {minutes:.1f}분")
print(f"최대 VRAM: allocated {peak_alloc:.1f}GiB / reserved {peak_resv:.1f}GiB (사용 가능 약 22GiB)")
print("저장 위치:", final)
# ---- 복원 기록용: 학습 직후 답변 1건 (새 세션에서 복원한 답변과 비교해 튜터에게 제출) ----
FastLanguageModel.for_inference(model)
rec = load(f"{D}/dev.jsonl")[0]
msgs = [{"role": "user", "content": INSTR.format(context=rec["context"], question=rec["question"])}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tok(text, return_tensors="pt").to("cuda")
with torch.no_grad():
    gen = model.generate(**inputs, max_new_tokens=256, do_sample=False, eos_token_id=im_end, pad_token_id=tok.pad_token_id)
after_answer = tok.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
json.dump(dict(id=rec["id"], question=rec["question"], context=rec["context"], answer_after_training=after_answer,
               adapter_dir=final, generation="greedy, max_new_tokens=256, enable_thinking=False"),
          open(f"{OUT}/restore_record_after_training.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\n[학습 직후 답변 (복원 기록용)]\n질문:", rec["question"], "\n답변:", after_answer)

wandb.run.summary.update(dict(first_loss=losses[0], last_loss=losses[-1], minutes=round(minutes, 1),
                              peak_vram_allocated_gib=round(peak_alloc, 2), peak_vram_reserved_gib=round(peak_resv, 2)))
wandb.finish()