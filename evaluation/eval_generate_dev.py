import os, json, time, hashlib, importlib.metadata as md, torch
from unsloth import FastLanguageModel   # 새 세션에서 가장 먼저
from google.colab import drive
drive.mount('/content/drive')

MODE = "base"      # "base": 기본 모델 / "dora": 학습한 어댑터 (각각 새 세션에서 한 번씩 돌립니다)
ADAPTER_DIR = None   # MODE="dora"일 때 평가할 어댑터 폴더 (체크포인트 폴더도 가능). None이면 project4_dora/adapter_dora
TAG = None           # 결과 파일 이름표 (예: "dora_ep050"). None이면 MODE 이름을 씁니다
assert MODE in ("base", "dora"), f'MODE는 "base" 또는 "dora"(소문자)만 가능합니다: {MODE!r}'
SPLIT = "dev"      # 개발 문항 (지정 원문 비교). 최종 평가는 5단계에서 검색 지문으로 따로 합니다.

D = "/content/drive/MyDrive/project4_data"
OUT = "/content/drive/MyDrive/project4_dora"
ADAPTER = ADAPTER_DIR or f"{OUT}/adapter_dora"
NAME = TAG or MODE
BASE = "unsloth/Qwen3-14B-unsloth-bnb-4bit"
BASE_REV = "46105e245750aad3be7fd1d81c21cb03a0e438ed"
MAXLEN, MAX_NEW = 2048, 256            # 서빙 한도 2,048: 프롬프트 + 답변 합
INSTR = "다음 지문만 근거로 질문에 답하세요.\n\n[지문]\n{context}\n\n[질문]\n{question}"   # 학습 때와 같은 지시문

if MODE == "base":
    model, tok = FastLanguageModel.from_pretrained(
        model_name=BASE, revision=BASE_REV, max_seq_length=MAXLEN, load_in_4bit=True)
else:
    try:
        model, tok = FastLanguageModel.from_pretrained(model_name=ADAPTER, max_seq_length=MAXLEN, load_in_4bit=True)
    except Exception as e:
        print("어댑터 폴더 직접 로드 실패, PEFT로 다시 시도:", repr(e)[:200])
        from peft import PeftModel
        model, tok = FastLanguageModel.from_pretrained(
            model_name=BASE, revision=BASE_REV, max_seq_length=MAXLEN, load_in_4bit=True)
        model = PeftModel.from_pretrained(model, ADAPTER)
FastLanguageModel.for_inference(model)
im_end = tok.convert_tokens_to_ids("<|im_end|>")

rows = [json.loads(l) for l in open(f"{D}/{SPLIT}.jsonl", encoding="utf-8")]
out, t0 = [], time.time()
for i, r in enumerate(rows):
    msgs = [{"role": "user", "content": INSTR.format(context=r["context"], question=r["question"])}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tok(text, return_tensors="pt").to("cuda")
    n_prompt = inputs["input_ids"].shape[1]
    max_new = max(1, min(MAX_NEW, MAXLEN - n_prompt))
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, eos_token_id=im_end,
                             pad_token_id=tok.pad_token_id)
    ids = gen[0][n_prompt:].tolist()
    ended = bool(ids) and ids[-1] == im_end
    out.append(dict(id=r["id"], source=r["source"], pages=r["pages"], question=r["question"], reference=r["answer"],
                    generated=tok.decode(ids, skip_special_tokens=True).strip(),
                    prompt_tokens=n_prompt, max_new=max_new, gen_tokens=len(ids), ended=ended, mode=MODE))
    if (i + 1) % 10 == 0 or i + 1 == len(rows):
        print(f"{i + 1}/{len(rows)} 완료 | {(time.time() - t0) / 60:.1f}분")

path = f"{OUT}/gen_{SPLIT}_{NAME}.jsonl"
with open(path, "w", encoding="utf-8") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
settings = dict(mode=MODE, split=SPLIT, base=BASE, base_revision=BASE_REV, adapter=ADAPTER if MODE == "dora" else None,
                do_sample=False, max_new_tokens=MAX_NEW, max_total=MAXLEN, enable_thinking=False, instr=INSTR,
                data_sha256=hashlib.sha256(open(f"{D}/{SPLIT}.jsonl", "rb").read()).hexdigest()[:16],
                versions={p: md.version(p) for p in ["unsloth", "peft", "trl", "transformers", "torch", "bitsandbytes"]})
json.dump(settings, open(f"{OUT}/gen_{SPLIT}_{NAME}_settings.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

n = len(out)
print(f"\n=== {MODE} 생성 요약 ({SPLIT}) ===")
print(f"문항 {n} | 평균 답변 {sum(len(r['generated']) for r in out)/n:.0f}자 (정답 평균 {sum(len(r['reference']) for r in out)/n:.0f}자)")
print(f"정상 종료(<|im_end|>) {sum(r['ended'] for r in out)}/{n} | 서빙 한도로 답변 공간이 줄어든 문항 {sum(r['max_new'] < MAX_NEW for r in out)}건")
print("저장:", path)
r0 = out[0]
print("\n[샘플]\n질문:", r0["question"], "\n정답:", r0["reference"], "\n생성:", r0["generated"])
