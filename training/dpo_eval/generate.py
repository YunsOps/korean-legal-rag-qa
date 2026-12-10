# robust_final_eval 132개 질문에 SFT(강건성 QLoRA)와 DPO 어댑터로 답을 생성합니다.
# 실행: eval_dpo_colab.ipynb (Colab L4). 입력은 build_prompts.py가 만든 final_prompts.jsonl (검색 지문 7개 포함)
# 서빙 설정과 같게: 채팅 형식 user 한 메시지, 생각 끔, greedy(temperature 0), 출력 상한 1024토큰
# 런타임이 끊겨도 이미 생성한 답은 건너뛰고 이어서 생성합니다.
import os, json, time, hashlib, importlib.metadata as md
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

DRIVE = "/content/drive/MyDrive"
PROMPTS = os.environ["EVAL_PROMPTS"]                        # final_prompts.jsonl 경로
OUT = os.environ.get("EVAL_OUT", f"{DRIVE}/project4_qlora_dpo/final_eval")
DPO_DIR = os.environ.get("DPO_ADAPTER", f"{DRIVE}/project4_qlora_dpo/adapter_qlora_dpo")
LIMIT = int(os.environ.get("EVAL_LIMIT", "0"))              # 0이면 전부, SMOKE는 앞의 몇 개만
BASE, BASE_REV = "unsloth/Qwen3-14B-unsloth-bnb-4bit", "46105e245750aad3be7fd1d81c21cb03a0e438ed"
SFT_REPO, SFT_REV = "aicampusLLM/team04", "e1142b71410f7e18c4d3bbcac564da604292e42b"
SFT_SHA256 = "edbaff20e9c418e1f818e22fb2f46d40b9167e0d638bd41dcfe60eed17e1bb3f"
MAX_NEW = 1024                                               # evaluation/experiment.py build_model의 max_tokens
IM_END = "<|im_end|>"


def secret(key):
    if os.environ.get(key):
        return os.environ[key]
    from google.colab import userdata
    return userdata.get(key)


def lora_sum(state):
    return sum(v.float().abs().sum().item() for k, v in state.items() if "lora_" in k)


rows = [json.loads(line) for line in open(PROMPTS, encoding="utf-8")]
assert len(rows) == 132 and len({(r["id"], r["kind"]) for r in rows}) == 132, "final_prompts.jsonl은 33문항 × 4질문이어야 합니다"
if LIMIT:
    rows = rows[:LIMIT]
os.makedirs(OUT, exist_ok=True)

# ---- 어댑터 확인: SFT는 PR #4 해시, DPO는 SFT와 다른 학습된 값 ----
SFT = snapshot_download(SFT_REPO, revision=SFT_REV, token=secret("HF_TOKEN"))
got = hashlib.sha256(open(f"{SFT}/adapter_model.safetensors", "rb").read()).hexdigest()
assert got == SFT_SHA256, f"SFT 어댑터 해시가 PR #4 값과 다릅니다: {got}"
dpo_file = f"{DPO_DIR}/adapter_model.safetensors"
assert os.path.exists(dpo_file), f"DPO 어댑터가 없습니다: {dpo_file}"
sft_sum, dpo_sum = lora_sum(load_file(f"{SFT}/adapter_model.safetensors")), lora_sum(load_file(dpo_file))
assert abs(sft_sum - dpo_sum) > 1e-6 * sft_sum, "DPO 어댑터가 SFT와 같습니다"
dpo_sha = hashlib.sha256(open(dpo_file, "rb").read()).hexdigest()
print(f"SFT {SFT_REPO}@{SFT_REV[:7]} (LoRA 합 {sft_sum:.3f}) | DPO {DPO_DIR} (LoRA 합 {dpo_sum:.3f}, sha256 {dpo_sha[:8]})")

# ---- 모델: 4bit 기본 모델 하나에 두 어댑터를 올리고 바꿔 가며 생성 ----
tok = AutoTokenizer.from_pretrained(SFT)
im_end = tok.convert_tokens_to_ids(IM_END)
assert tok.eos_token == IM_END, f"eos가 {IM_END}가 아닙니다 ({tok.eos_token})"
base = AutoModelForCausalLM.from_pretrained(BASE, revision=BASE_REV, dtype=torch.bfloat16, device_map={"": 0})
model = PeftModel.from_pretrained(base, SFT, adapter_name="sft")
model.load_adapter(DPO_DIR, adapter_name="dpo")
model.eval()


def generate(question_row):
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": f"다음 지문만 근거로 질문에 답하세요.\n\n[지문]\n{question_row['context']}\n\n[질문]\n{question_row['question']}"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False, eos_token_id=im_end,
                             pad_token_id=tok.pad_token_id)
    ids = out[0][inputs["input_ids"].shape[1]:].tolist()
    return dict(answer=tok.decode(ids, skip_special_tokens=True).strip(), prompt_tokens=inputs["input_ids"].shape[1],
                gen_tokens=len(ids), ended=bool(ids) and ids[-1] == im_end, seconds=round(time.time() - t0, 2))


torch.cuda.reset_peak_memory_stats()
for tag in ("sft", "dpo"):
    model.set_adapter(tag)
    path = f"{OUT}/gen_{tag}{'_smoke' if LIMIT else ''}.jsonl"
    done = {(r["id"], r["kind"]) for r in map(json.loads, open(path, encoding="utf-8"))} if os.path.exists(path) else set()
    todo = [r for r in rows if (r["id"], r["kind"]) not in done]
    print(f"[{tag}] 생성할 질문 {len(todo)}개 (이미 생성 {len(done)}개)")
    t0 = time.time()
    for n, r in enumerate(todo, 1):
        record = dict(id=r["id"], kind=r["kind"], model=tag, question=r["question"], **generate(r))
        with open(path, "a", encoding="utf-8") as f:   # 한 줄씩 바로 써서 끊겨도 남김
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if n % 10 == 0 or n == len(todo):
            print(f"[{tag}] {n}/{len(todo)} · {(time.time() - t0) / 60:.1f}분 · 방금 {record['gen_tokens']}토큰", flush=True)
    got_rows = list(map(json.loads, open(path, encoding="utf-8")))
    assert len({(r["id"], r["kind"]) for r in got_rows}) == len(rows), f"[{tag}] 생성 수가 질문 수와 다릅니다"
    print(f"[{tag}] 완료: 끝 토큰으로 끝난 답 {sum(r['ended'] for r in got_rows)}/{len(got_rows)}"
          f" · 평균 {sum(r['gen_tokens'] for r in got_rows) / len(got_rows):.0f}토큰")

settings = dict(base=BASE, base_revision=BASE_REV, sft=f"{SFT_REPO}@{SFT_REV}", sft_sha256=SFT_SHA256,
                dpo_adapter=DPO_DIR, dpo_sha256=dpo_sha, max_new_tokens=MAX_NEW, do_sample=False, enable_thinking=False,
                prompts_sha256=hashlib.sha256(open(PROMPTS, "rb").read()).hexdigest(), n_questions=len(rows),
                peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                versions={p: md.version(p) for p in ("transformers", "peft", "torch", "bitsandbytes")})
json.dump(settings, open(f"{OUT}/gen_settings{'_smoke' if LIMIT else ''}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("생성 완료:", json.dumps(settings, ensure_ascii=False))
