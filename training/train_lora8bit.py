import os, json, time, math, hashlib, importlib.metadata as md, torch
from unsloth import FastLanguageModel   # 반드시 가장 먼저
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from transformers import AutoTokenizer
from unsloth.chat_templates import train_on_responses_only
if not os.path.ismount('/content/drive'):   # 백그라운드 실행(python 프로세스)에서는 노트북에서 먼저 마운트해 둡니다
    from google.colab import drive
    drive.mount('/content/drive')

D = "/content/drive/MyDrive/project4_data"           # 공유받은 데이터 폴더 (바로가기)
OUT = "/content/drive/MyDrive/project4_lora8bit_1ep"  # 후보 B 전용 폴더
os.makedirs(OUT, exist_ok=True)

# ---- 설정 (네 후보가 같은 값을 써야 합니다) ----
SMOKE = os.environ.get("LORA8_SMOKE", "1") == "1"   # 기본은 8문항 3스텝 점검용. 본 학습은 LORA8_SMOKE=0으로 실행
MAXLEN, SEED = 2048, 3407
EPOCHS, LR, GA, WARMUP = 1, 2e-4, 8, 3          # 1 epoch (총 105스텝), 0.25 epoch마다 저장
RUN = "lora8bit-r16-sft-1ep" + ("-smoke" if SMOKE else "")

# 팀 공통 기본 모델 (토크나이저/채팅 템플릿 기준). 이미 4bit로 양자화된 저장소라 8bit로는 올릴 수 없습니다.
REF_BASE = "unsloth/Qwen3-14B-unsloth-bnb-4bit"
REF_REV = "46105e245750aad3be7fd1d81c21cb03a0e438ed"   # serve_team.py와 동일
# 8bit로 올릴 16bit 원본 저장소. revision은 팀과 정해 40자 커밋 SHA로 고정합니다.
BASE = "unsloth/Qwen3-14B"
BASE_REV = "b8755c0b498d7b538068383748d6dc20397b4d1f"   # 2025-05-13 커밋 (4bit 기준 모델과 같은 날, 그 직전)
assert BASE_REV and len(BASE_REV) == 40, "BASE_REV에 8bit용 원본 저장소의 40자 커밋 SHA를 넣으세요 (팀과 합의한 값)"

INSTR = "다음 지문만 근거로 질문에 답하세요.\n\n[지문]\n{context}\n\n[질문]\n{question}"   # 팀 공통 지시문

# W&B 없이 학습합니다. loss 기록은 train_summary.json의 loss_history에 남습니다.

# ---- 후보 B의 유일한 차이: 기본 모델을 8bit로 올림 ----
model, tok = FastLanguageModel.from_pretrained(
    model_name=BASE, revision=BASE_REV, max_seq_length=MAXLEN, load_in_4bit=False, load_in_8bit=True)
qc = getattr(model.config, "quantization_config", None)
qc = qc.to_dict() if hasattr(qc, "to_dict") else (qc or {})
assert qc.get("load_in_8bit") and not qc.get("load_in_4bit"), f"8bit로 올라가지 않았습니다: {qc}"
model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=16, random_state=SEED)

# ---- 토크나이저/채팅 템플릿이 팀 기준(serve_team.py)과 같은지 대조 ----
ref_tok = AutoTokenizer.from_pretrained(REF_BASE, revision=REF_REV)
assert tok.get_vocab() == ref_tok.get_vocab(), "어휘가 팀 기준 토크나이저와 다릅니다"
# 16bit 원본 템플릿은 content가 None일 때만 빈 문자열로 바꾸는 점이 다릅니다 (88자 차이).
# 서빙과 같은 파일을 쓰도록 팀 기준 템플릿으로 교체하고, 아래에서 학습 문항 전체의 렌더링 결과가 같은지 확인합니다.
RAW_TEMPLATE = tok.chat_template
TEMPLATE_REPLACED = RAW_TEMPLATE != ref_tok.chat_template
tok.chat_template = ref_tok.chat_template
print("토크나이저: 팀 기준과 일치 | 채팅 템플릿:", "팀 기준으로 교체" if TEMPLATE_REPLACED else "팀 기준과 일치")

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
if TEMPLATE_REPLACED:
    def to_text_raw(r):
        msgs = [{"role": "user", "content": INSTR.format(context=r["context"], question=r["question"])},
                {"role": "assistant", "content": r["answer"]}]
        return tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False, chat_template=RAW_TEMPLATE)
    n_diff = sum(to_text_raw(r) != t for r, t in zip(train, ds["text"]))
    assert n_diff == 0, f"두 템플릿의 렌더링 결과가 다른 문항이 {n_diff}개 있습니다"
    print(f"템플릿 교체 검증: 학습 문항 {len(train)}개 모두 원본 템플릿과 렌더링 결과 동일")
lens = [len(tok(t)["input_ids"]) for t in ds["text"]]
assert max(lens) <= MAXLEN, f"MAXLEN {MAXLEN}을 넘는 문항이 있습니다 (최대 {max(lens)})"
print(f"문항 {len(ds)} | 최대 {max(lens)}토큰 | 합계 {sum(lens):,}토큰")

CK = f"{OUT}/ckpt_smoke" if SMOKE else f"{OUT}/ckpt"
args = SFTConfig(
    output_dir=CK, dataset_text_field="text", max_length=MAXLEN, packing=False,
    per_device_train_batch_size=1, gradient_accumulation_steps=GA,
    learning_rate=LR, num_train_epochs=EPOCHS, max_steps=3 if SMOKE else -1,
    warmup_steps=WARMUP, lr_scheduler_type="linear", optim="adamw_8bit", bf16=True,
    logging_steps=1, save_strategy="steps", save_steps=27, save_total_limit=None,   # 체크포인트 27, 54, 81, 105(끝)
    seed=SEED, report_to="none", run_name=RUN)
trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds, args=args)
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n<think>\n\n</think>\n\n")

# ---- SFT 사전 점검: 대화 형식 토큰, 학습 대상 토큰 > 0, 답변이 잘리지 않았는지 ----
print("\n[샘플 1 입력 앞부분]\n", ds[0]["text"][:300].replace("\n", "\\n"))
tds = trainer.train_dataset
assert "labels" in tds.column_names, f"labels 컬럼이 없습니다 (컬럼: {tds.column_names})"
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
peak_alloc = torch.cuda.max_memory_allocated() / 2**30
peak_resv = torch.cuda.max_memory_reserved() / 2**30

# ---- 학습 점검과 저장 ----
hist = [h for h in trainer.state.log_history if "loss" in h]
losses = [h["loss"] for h in hist]
assert losses and all(math.isfinite(x) for x in losses), "loss가 NaN이거나 기록이 없습니다"
final = f"{OUT}/adapter_lora8bit_smoke" if SMOKE else f"{OUT}/adapter_lora8bit"
model.save_pretrained(final)
tok.save_pretrained(final)     # 제출용 tokenizer.json과 chat_template.jinja는 튜터가 지정한 파일로 바꿉니다
acfg = json.load(open(f"{final}/adapter_config.json"))
with open(f"{final}/adapter_model.safetensors", "rb") as f:
    adapter_sha256 = hashlib.file_digest(f, "sha256").hexdigest()

summary = dict(
    method="8bit LoRA", base_model=BASE, base_revision=BASE_REV, ref_base=REF_BASE, ref_revision=REF_REV,
    quantization={k: v for k, v in qc.items() if isinstance(v, (str, int, float, bool, type(None), list))},   # 함수 등 JSON에 못 넣는 값 제외
    chat_template_replaced_with_ref=TEMPLATE_REPLACED, lora_r=acfg.get("r"), lora_alpha=acfg.get("lora_alpha"), use_dora=acfg.get("use_dora"),
    use_rslora=acfg.get("use_rslora"), learning_rate=LR, per_device_batch=1, grad_accum=GA, max_length=MAXLEN,
    epochs=EPOCHS, warmup_steps=WARMUP, optimizer="adamw_8bit", seed=SEED, instr=INSTR,
    n_train=len(ds), train_tokens=sum(lens), trainable_tokens_per_sample_mean=sum(n_train) // len(n_train),
    global_step=trainer.state.global_step, first_loss=losses[0], last_loss=losses[-1], minutes=round(minutes, 1),
    data_sha256={fn: hashlib.sha256(open(f"{D}/{fn}", "rb").read()).hexdigest()[:16]
                 for fn in ["train.jsonl", "dev.jsonl", "final_eval.jsonl"]},
    adapter_sha256=adapter_sha256,
    versions={p: md.version(p) for p in ["unsloth", "peft", "trl", "transformers", "torch", "bitsandbytes"]},
    peak_vram_allocated_gib=round(peak_alloc, 2), peak_vram_reserved_gib=round(peak_resv, 2),
    adapter_dir=final, checkpoint_dir=CK, loss_history=losses)
json.dump(summary, open(f"{OUT}/train_summary{'_smoke' if SMOKE else ''}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

print("\n===== 보고용 =====")
print("모델명:", BASE, "| revision:", BASE_REV[:8], "| 방식: 8bit LoRA r=%s alpha=%s" % (acfg.get("r"), acfg.get("lora_alpha")))
print(f"문항 수: {len(ds)} | 스텝: {trainer.state.global_step} | loss: {losses[0]:.4f} → {losses[-1]:.4f} | 시간 {minutes:.1f}분")
print(f"최대 VRAM: allocated {peak_alloc:.1f}GiB / reserved {peak_resv:.1f}GiB (사용 가능 약 22GiB)")
print("저장 위치:", final)
print(f"ADAPTER_SHA256={adapter_sha256}")

# ---- 복원 기록용: 학습 직후 답변 1건 ----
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
