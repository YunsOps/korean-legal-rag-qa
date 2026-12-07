# 8bit LoRA 체크포인트별 개발 문항(dev 39개) loss 계산 — 최적 체크포인트 선택 기록용
# 학습과 같은 방식: 팀 지시문 + enable_thinking=False, 답변 부분(빈 think 블록 뒤)만 loss 계산
import os, json, hashlib, time, torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
if not os.path.ismount('/content/drive'):
    from google.colab import drive
    drive.mount('/content/drive')

D = "/content/drive/MyDrive/project4_data"
OUT = "/content/drive/MyDrive/project4_lora8bit_1ep"
BASE, BASE_REV = "unsloth/Qwen3-14B", "b8755c0b498d7b538068383748d6dc20397b4d1f"
INSTR = "다음 지문만 근거로 질문에 답하세요.\n\n[지문]\n{context}\n\n[질문]\n{question}"
RESP = "<|im_start|>assistant\n<think>\n\n</think>\n\n"   # 학습 때 train_on_responses_only의 response_part
STEPS = [27, 54, 81, 105]

tok = AutoTokenizer.from_pretrained(f"{OUT}/adapter_lora8bit")   # 학습에 쓴(팀 기준으로 교체한) 템플릿
dev = [json.loads(l) for l in open(f"{D}/dev.jsonl", encoding="utf-8")]

items = []
for r in dev:
    msgs = [{"role": "user", "content": INSTR.format(context=r["context"], question=r["question"])},
            {"role": "assistant", "content": r["answer"]}]
    text = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
    cut = text.rindex(RESP) + len(RESP)
    enc = tok(text, return_offsets_mapping=True)
    ids = enc["input_ids"]
    labels = [-100 if s < cut else t for t, (s, _) in zip(ids, enc["offset_mapping"])]
    assert sum(l != -100 for l in labels) > 0
    assert r["answer"].strip() in tok.decode([l for l in labels if l != -100])
    items.append((torch.tensor([ids]), torch.tensor([labels])))
print(f"dev {len(items)}문항 | 답변 토큰 합계 {sum(int((l != -100).sum()) for _, l in items)}")

model = AutoModelForCausalLM.from_pretrained(
    BASE, revision=BASE_REV, device_map="cuda", torch_dtype=torch.bfloat16,
    quantization_config=BitsAndBytesConfig(load_in_8bit=True))
model.eval()

@torch.no_grad()
def dev_loss(m):
    tot, n, per = 0.0, 0, []
    for ids, lab in items:
        logits = m(input_ids=ids.cuda()).logits[0, :-1].float()
        tgt = lab[0, 1:].cuda()
        s = F.cross_entropy(logits, tgt, ignore_index=-100, reduction="sum").item()
        k = int((tgt != -100).sum())
        tot, n = tot + s, n + k
        per.append(s / k)
    return tot / n, sum(per) / len(per)

res = {}
t0 = time.time()
tl, il = dev_loss(model)
res["base(0)"] = dict(step=0, dev_loss_token=round(tl, 4), dev_loss_item=round(il, 4))
print("RES base", res["base(0)"], flush=True)

pm = None
for s in STEPS:
    ck = f"{OUT}/ckpt/checkpoint-{s}"
    with open(f"{ck}/adapter_model.safetensors", "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if pm is None:
        pm = PeftModel.from_pretrained(model, ck, adapter_name=f"s{s}")
    else:
        pm.load_adapter(ck, adapter_name=f"s{s}")
    pm.set_adapter(f"s{s}")
    pm.eval()
    tl, il = dev_loss(pm)
    res[f"checkpoint-{s}"] = dict(step=s, dev_loss_token=round(tl, 4), dev_loss_item=round(il, 4), adapter_sha256=sha)
    print("RES", s, res[f"checkpoint-{s}"], flush=True)

best = min((v for k, v in res.items() if k != "base(0)"), key=lambda v: v["dev_loss_token"])
final_sha = hashlib.file_digest(open(f"{OUT}/adapter_lora8bit/adapter_model.safetensors", "rb"), "sha256").hexdigest()
out = dict(results=res, best_by_dev_loss=best["step"], final_adapter_sha256=final_sha,
           final_equals_checkpoint_105=(final_sha == res["checkpoint-105"]["adapter_sha256"]),
           metric="dev 39문항 답변 토큰 평균 cross-entropy (토큰 가중), 문항 평균도 함께", minutes=round((time.time() - t0) / 60, 1))
json.dump(out, open(f"{OUT}/dev_loss_by_checkpoint.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("DONE", json.dumps(out, ensure_ascii=False), flush=True)
