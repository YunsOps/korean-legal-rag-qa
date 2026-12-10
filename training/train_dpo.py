# DPO 강건성 학습: 강건성 QLoRA(팀 HF PR #4)에서 시작해 training/dpo 선호쌍으로 학습합니다.
# 실행: train_dpo_colab.ipynb (Colab L4). 기본은 SMOKE(가장 긴 8쌍 3스텝), 본 학습은 DPO_SMOKE=0.
# 설치: pip install "trl==1.20.0" "transformers==5.17.0" "peft==0.22.0"  (TRL 0.25는 transformers 5.x에서 import 실패)
import os, json, time, math, hashlib, shutil, importlib.metadata as md
import torch, wandb
from datasets import Dataset
from huggingface_hub import snapshot_download
from peft import PeftModel, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import DPOConfig, DPOTrainer

assert md.version("trl") == "1.20.0", f"trl 1.20.0이 필요합니다 (설치: {md.version('trl')})"

# ---- 설정 ----
SMOKE = os.environ.get("DPO_SMOKE", "1") == "1"
DRIVE = "/content/drive/MyDrive"
OUT = f"{DRIVE}/project4_qlora_dpo"
DATA = f"{OUT}/data"                           # pairs_*.jsonl. 팀 project4_data는 공유 바로가기라 읽기 전용
TAG = "_smoke" if SMOKE else ""
BASE, BASE_REV = "unsloth/Qwen3-14B-unsloth-bnb-4bit", "46105e245750aad3be7fd1d81c21cb03a0e438ed"
# PR #4 "QLoRA 파인튜닝 반영(강건성)" (team04_kgn). refs/pr/4는 움직이므로 12-10 커밋으로 고정
SFT_REPO, SFT_REV = "aicampusLLM/team04", "e1142b71410f7e18c4d3bbcac564da604292e42b"
SFT_SHA256 = "edbaff20e9c418e1f818e22fb2f46d40b9167e0d638bd41dcfe60eed17e1bb3f"   # PR #4 설명의 ADAPTER_SHA256
MAXLEN, SEED, BETA = 2048, 3407, 0.1           # MAXLEN = 서빙 한도
EPOCHS, LR, GA, WARMUP, EVAL_STEPS = 2, 5e-6, 8, 3, 3   # 257쌍 / 유효 배치 8 = 33스텝/epoch
if SMOKE:
    LR, WARMUP = 1e-4, 0                       # 3스텝 안에 보상 차이가 보이도록. 연결 점검용이라 품질 판단에 안 씀
IM_END = "<|im_end|>"
CK, BEST_DIR, BEST_JSON = f"{OUT}/ckpt{TAG}", f"{OUT}/best_adapter{TAG}", f"{OUT}/best_info{TAG}.json"


def secret(key):
    # 노트북이 하위 프로세스로 실행하면 Colab Secrets를 못 읽으므로 환경 변수를 먼저 봄
    if os.environ.get(key):
        return os.environ[key]
    from google.colab import userdata
    return userdata.get(key)


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


# ---- 1. SFT 어댑터: 받은 파일이 PR #4의 어댑터인지, QLoRA 설정인지 확인 ----
if not os.path.isdir(DRIVE):
    from google.colab import drive
    drive.mount("/content/drive")
os.makedirs(OUT, exist_ok=True)
USE_WANDB = bool(os.environ.get("WANDB_API_KEY"))   # 키가 없으면 로그는 Drive의 log·summary JSON에만 남음
print("wandb:", "사용" if USE_WANDB else "WANDB_API_KEY 없음, 끔")
SFT = snapshot_download(SFT_REPO, revision=SFT_REV, token=secret("HF_TOKEN"))
got = hashlib.sha256(open(f"{SFT}/adapter_model.safetensors", "rb").read()).hexdigest()
assert got == SFT_SHA256, f"어댑터 해시가 PR #4 값과 다릅니다: {got}"
acfg = json.load(open(f"{SFT}/adapter_config.json"))
assert acfg["base_model_name_or_path"] == BASE, f"기본 모델이 다릅니다: {acfg['base_model_name_or_path']}"
assert acfg["r"] == 16 and not acfg.get("use_dora") and not acfg.get("use_rslora"), "QLoRA 설정(r16, DoRA·rsLoRA 아님)이 아닙니다"
print(f"SFT 어댑터 {SFT_REPO}@{SFT_REV[:7]} 확인 (sha256 {got[:8]})")

# ---- 2. 모델: 4bit 기본 모델 + 학습할 SFT 어댑터 "default". 참조용 "ref"는 DPOTrainer가 복사해 만듦 ----
tok = AutoTokenizer.from_pretrained(SFT)
assert tok.eos_token == IM_END, f"eos가 {IM_END}가 아닙니다 ({tok.eos_token}). TRL이 답 끝에 eos를 붙이므로 끝 토큰이 틀어짐"
base = AutoModelForCausalLM.from_pretrained(BASE, revision=BASE_REV, dtype=torch.bfloat16, device_map={"": 0})
base.enable_input_require_grads()   # prepare_model_for_kbit_training 대신: embed·lm_head를 fp32로 올리지 않아 약 3GiB 절약
model = PeftModel.from_pretrained(base, SFT, adapter_name="default", is_trainable=True)


# ---- 3. 데이터: prompt는 서빙과 같은 채팅 형식, 답 끝 <|im_end|>는 TRL이 eos로 붙임 ----
def to_row(r):
    prompt = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    return dict(prompt=prompt, chosen=r["chosen"].strip(), rejected=r["rejected"].strip(), type=r["type"])


def n_tok(text):
    return len(tok(text, add_special_tokens=False)["input_ids"])


def full_len(row):
    return n_tok(row["prompt"]) + max(n_tok(row["chosen"]), n_tok(row["rejected"])) + 1   # +1: eos


train_raw, dev_raw = read_jsonl(f"{DATA}/pairs_train.jsonl"), read_jsonl(f"{DATA}/pairs_dev.jsonl")
assert {r["source"] for r in train_raw}.isdisjoint(r["source"] for r in dev_raw), "학습·검증 쌍의 PDF가 겹칩니다"
for r in train_raw + dev_raw:
    assert r["prompt"].startswith("다음 지문만 근거로 질문에 답하세요."), f"{r['source_id']}: 팀 지시문 형식이 아닙니다"
    assert r["chosen"].strip() != r["rejected"].strip(), f"{r['source_id']}: chosen과 rejected가 같습니다"

train_rows, dev_rows = [to_row(r) for r in train_raw], [to_row(r) for r in dev_raw]
assert all(full_len(x) <= MAXLEN for x in dev_rows), "검증 쌍에 MAXLEN을 넘는 쌍이 있습니다"
# 서빙 한도를 넘는 쌍은 서빙에서 나올 수 없는 입력이라 뺌 (12-10 기준 3쌍: 2049·3316·8272, 모두 B)
over = [(r["source_id"], full_len(x)) for r, x in zip(train_raw, train_rows) if full_len(x) > MAXLEN]
print(f"MAXLEN {MAXLEN} 초과로 뺀 학습 쌍 {len(over)}개: {over}")
assert len(over) <= 5, "MAXLEN을 넘는 쌍이 예상(3개)보다 많습니다. 데이터나 토크나이저를 확인하세요"
keep = [i for i, x in enumerate(train_rows) if full_len(x) <= MAXLEN]
if SMOKE:   # 메모리 최대치를 보도록 가장 긴 쌍으로
    keep = sorted(keep, key=lambda i: -full_len(train_rows[i]))[:8]
    dev_raw, dev_rows = dev_raw[:4], dev_rows[:4]
train_raw, train_rows = [train_raw[i] for i in keep], [train_rows[i] for i in keep]
train_ds, dev_ds = Dataset.from_list(train_rows), Dataset.from_list(dev_rows)
print(f"학습 {len(train_ds)}쌍 | 검증 {len(dev_ds)}쌍 | prompt+답 최대 {max(map(full_len, train_rows + dev_rows))}토큰")

# ---- 4. 학습 설정 ----
if SMOKE:   # SMOKE는 매번 처음부터. 본 학습 폴더는 건드리지 않음
    shutil.rmtree(CK, ignore_errors=True)
    shutil.rmtree(BEST_DIR, ignore_errors=True)
    if os.path.exists(BEST_JSON):
        os.remove(BEST_JSON)
args = DPOConfig(
    output_dir=CK, beta=BETA, loss_type=["sigmoid"], max_length=MAXLEN,
    per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=GA,
    learning_rate=LR, num_train_epochs=EPOCHS, max_steps=3 if SMOKE else -1, warmup_steps=WARMUP,
    lr_scheduler_type="linear", optim="paged_adamw_8bit", bf16=True,
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=1, eval_strategy="steps", eval_steps=1 if SMOKE else EVAL_STEPS,
    save_strategy="steps", save_steps=11, save_total_limit=1,   # Colab이 끊기면 이어 학습하는 용도
    seed=SEED, report_to="wandb" if USE_WANDB else "none", run_name="qlora-r16-dpo" + TAG)


class SaveBestDev(TrainerCallback):
    """dev DPO loss가 최저를 갱신할 때만 학습 어댑터를 저장. 이어 학습해도 최저값을 파일에서 복원"""

    def __init__(self):
        info = json.load(open(BEST_JSON)) if os.path.exists(BEST_JSON) else {}
        self.best, self.step = info.get("best_dev_loss", math.inf), info.get("best_step")
        self.active = True   # 학습 뒤 점검용 평가(유형별 부분 평가)가 최적 어댑터를 덮어쓰지 않도록 끔

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kw):
        loss = (metrics or {}).get("eval_loss")
        if self.active and state.global_step > 0 and loss is not None and math.isfinite(loss) and loss < self.best:
            self.best, self.step = loss, state.global_step
            model.save_pretrained(BEST_DIR, selected_adapters=["default"])
            json.dump(dict(best_dev_loss=loss, best_step=state.global_step), open(BEST_JSON, "w"))
            print(f"[best] step {state.global_step} dev DPO loss {loss:.4f}")


best_cb = SaveBestDev()
if USE_WANDB:
    wandb.init(project="korean-legal-rag-qa", name=args.run_name,
               config=dict(method="DPO", sft=f"{SFT_REPO}@{SFT_REV}", base_model=BASE, base_revision=BASE_REV, beta=BETA,
                           learning_rate=LR, grad_accum=GA, max_length=MAXLEN, epochs=EPOCHS, seed=SEED, warmup_steps=WARMUP))
trainer = DPOTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
                     processing_class=tok, callbacks=[best_cb])


def adapter_sum(name):
    return sum(p.detach().float().abs().sum().item() for n, p in model.named_parameters() if f".{name}." in n)


def ev(ds=None):
    """dev 평가. 보상 지표는 TRL이 log 단계에서 붙이므로 방금 기록된 log_history에서 읽음"""
    trainer.evaluate(eval_dataset=ds)
    h = trainer.state.log_history[-1]
    return dict(loss=h["eval_loss"], acc=h.get("eval_rewards/accuracies"), margin=h.get("eval_rewards/margins"),
                chosen_logps=h.get("eval_logps/chosen"), rejected_logps=h.get("eval_logps/rejected"))


# ---- 5. 사전 점검: 참조 = SFT 복사본, 토큰 잘림 없음, 답 끝 <|im_end|> 하나 ----
assert "ref" in model.peft_config, f"DPOTrainer가 참조 어댑터를 만들지 않았습니다: {list(model.peft_config)}"
assert not any(p.requires_grad for n, p in model.named_parameters() if ".ref." in n), "참조 어댑터가 학습되고 있습니다"
# TRL은 4bit+bf16이면 학습 어댑터만 bf16으로 바꾸는데(dpo_trainer.py 818행), LR 5e-6 갱신이 bf16 해상도보다 작아 사라지므로
# fp32로 남은 SFT 사본(ref)에서 되돌림. 옵티마이저는 train()에서 만들어지므로 아직 안전
for n, p in model.named_parameters():
    if ".default." in n:
        p.data = model.get_parameter(n.replace(".default.", ".ref.")).data.clone()
assert all(p.dtype == torch.float32 for n, p in model.named_parameters() if p.requires_grad), "학습 어댑터가 fp32가 아닙니다"
ref_sum0 = adapter_sum("ref")
assert ref_sum0 > 0 and abs(ref_sum0 - adapter_sum("default")) < 1e-6 * ref_sum0, "ref가 SFT 어댑터의 복사본이 아닙니다"
im_end_id = tok.convert_tokens_to_ids(IM_END)
for name, tds, src in (("학습", trainer.train_dataset, train_ds), ("검증", trainer.eval_dataset, dev_ds)):
    for i, x in enumerate(tds):
        assert len(x["prompt_ids"]) == n_tok(src[i]["prompt"]), f"{name} {i}번 prompt 토큰 수가 다릅니다 (잘림·경계 섞임)"
        for k in ("chosen_ids", "rejected_ids"):
            assert x[k].count(im_end_id) == 1 and x[k][-1] == im_end_id, f"{name} {i}번 {k} 끝: {tok.decode(x[k][-3:])!r}"
x = trainer.train_dataset[0]
print("[샘플 1 prompt 끝]", tok.decode(x["prompt_ids"][-12:]).replace("\n", "\\n"))
print("[샘플 1 chosen]", tok.decode(x["chosen_ids"]))
print("[샘플 1 rejected]", tok.decode(x["rejected_ids"]))

cks = [d for d in os.listdir(CK) if d.startswith("checkpoint-")] if os.path.isdir(CK) else []
last = f"{CK}/" + max(cks, key=lambda d: int(d.split("-")[1])) if cks else None
if last is None:
    # 새 학습인데 이전 최적 기록이 남아 있으면 이번 학습이 저장되지 않고 이전 어댑터가 최종으로 나감
    assert not os.path.exists(BEST_JSON), f"이전 실행의 {BEST_JSON}가 남아 있습니다. 옮기거나 새 OUT을 쓰세요"
    m0 = ev()
    print("학습 전 dev:", m0)
    assert abs(m0["loss"] - math.log(2)) < 1e-2, "학습 전 dev loss가 ln2가 아닙니다: 참조 모델이 SFT 어댑터가 아닙니다"
else:
    # transformers 5.17은 어댑터가 여러 개인 체크포인트에서 ref만 불러오고 학습 어댑터(default)는 빠뜨림(5.24에서 고쳐짐)
    sd = load_file(f"{last}/adapter_model.safetensors")
    set_peft_model_state_dict(model, sd, adapter_name="default")
    ck_sum = sum(v.float().abs().sum().item() for k, v in sd.items() if "lora_" in k)
    assert abs(adapter_sum("default") - ck_sum) < 1e-6 * ck_sum, "체크포인트의 학습 어댑터를 불러오지 못했습니다"
    assert abs(ck_sum - ref_sum0) > 1e-6 * ref_sum0, "체크포인트의 학습 어댑터가 SFT와 같습니다: 학습된 가중치가 저장되지 않았습니다"
    print(f"체크포인트 학습 어댑터 불러옴 (LoRA 합 {ck_sum:.3f}, SFT {ref_sum0:.3f})")

# ---- 6. 학습 (체크포인트가 있으면 이어서) ----
print("이어서 학습할 체크포인트:", last)
t0 = time.time()
torch.cuda.reset_peak_memory_stats()
trainer.train(resume_from_checkpoint=last)
minutes = (time.time() - t0) / 60
peak_gib = torch.cuda.max_memory_allocated() / 2**30

# ---- 7. 최적 스텝 어댑터로 되돌려 점검하고 저장 ----
logs = trainer.state.log_history
losses = [h["loss"] for h in logs if "loss" in h]
assert losses and all(map(math.isfinite, losses)), "loss가 NaN이거나 기록이 없습니다"
dev_hist = [dict(step=h["step"], loss=h["eval_loss"], acc=h.get("eval_rewards/accuracies"), margin=h.get("eval_rewards/margins"))
            for h in logs if "eval_loss" in h and h["step"] > 0]
assert best_cb.step is not None, "dev loss 기록이 없어 최적 스텝을 고를 수 없습니다"
best_cb.active = False
set_peft_model_state_dict(model, load_file(f"{BEST_DIR}/adapter_model.safetensors"), adapter_name="default")
check = ev()
print(f"최적 스텝 {best_cb.step} | 기록 {best_cb.best:.4f} | 재측정 {check}")
assert abs(check["loss"] - best_cb.best) < 1e-3, "불러온 어댑터의 dev loss가 기록과 다릅니다"
assert abs(adapter_sum("ref") - ref_sum0) < 1e-6 * ref_sum0, "참조 어댑터가 학습 중 바뀌었습니다"
assert check["margin"] and abs(check["margin"]) > 1e-4, "학습 뒤에도 보상 차이가 0입니다: 정책과 참조가 같은 어댑터로 계산됨"

# B는 rejected가 짧은 쌍이 대부분이라 '길면 좋다'로 학습됐는지 유형별로 따로 봄
by_type = {t: dict(n=len(idx), **ev(trainer.eval_dataset.select(idx)))
           for t in "ABD" if (idx := [i for i, x in enumerate(dev_ds) if x["type"] == t])}
print("유형별 dev:", json.dumps(by_type, ensure_ascii=False))

final = f"{OUT}/adapter_qlora_dpo{TAG}"
model.save_pretrained(final, selected_adapters=["default"])
tok.save_pretrained(final)
assert os.path.exists(f"{final}/adapter_model.safetensors"), f"{final}에 어댑터가 저장되지 않았습니다"
summary = dict(
    method="DPO sigmoid", sft=f"{SFT_REPO}@{SFT_REV}", sft_sha256=SFT_SHA256, base_model=BASE, base_revision=BASE_REV,
    beta=BETA, learning_rate=LR, grad_accum=GA, max_length=MAXLEN, epochs=EPOCHS, warmup_steps=WARMUP, seed=SEED,
    n_train=len(train_ds), n_dev=len(dev_ds), dropped_over_maxlen=over, global_step=trainer.state.global_step,
    first_loss=losses[0], last_loss=losses[-1], minutes=round(minutes, 1), peak_vram_allocated_gib=round(peak_gib, 2),
    selection="dev 31쌍 DPO loss 최저 (final_eval 미사용)", best_step=best_cb.step, best_dev=check, dev_by_type=by_type,
    dev_history=dev_hist, adapter_dir=final,
    data_sha256={f: hashlib.sha256(open(f"{DATA}/{f}", "rb").read()).hexdigest()[:16] for f in ("pairs_train.jsonl", "pairs_dev.jsonl")},
    versions={p: md.version(p) for p in ("trl", "transformers", "peft", "torch", "bitsandbytes")})
json.dump(summary, open(f"{OUT}/train_summary{TAG}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
json.dump(logs, open(f"{OUT}/train_log{TAG}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"{trainer.state.global_step}스텝 {minutes:.1f}분 | loss {losses[0]:.4f} → {losses[-1]:.4f} | 최대 VRAM {peak_gib:.1f}GiB | 저장 {final}")

# ---- 8. 학습 직후 답변 기록 (유형별 dev 1건씩) ----
model.eval()
model.config.use_cache = True   # 학습 중 끈 KV 캐시를 생성에서는 켬
records = []
for t in "ABD":
    r = next((x for x in dev_raw if x["type"] == t), None)
    if r is None:
        continue
    inputs = tok(to_row(r)["prompt"], return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=256, do_sample=False, eos_token_id=im_end_id, pad_token_id=tok.pad_token_id)
    answer = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    records.append(dict(type=t, source_id=r["source_id"], chosen=r["chosen"], rejected=r["rejected"], answer_after_dpo=answer))
    print(f"[{t}] chosen: {r['chosen']}\n    DPO 후: {answer}")
json.dump(records, open(f"{OUT}/restore_record_after_training{TAG}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

if USE_WANDB:
    wandb.run.summary.update(dict(best_step=best_cb.step, best_dev_loss=best_cb.best, minutes=round(minutes, 1), peak_vram_allocated_gib=round(peak_gib, 2)))
    wandb.finish()
