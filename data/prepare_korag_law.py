"""KoRAG 법률 데이터 전처리 (4차 프로젝트 공용 데이터 생성)

Colab에서 셀 단위로 실행한 코드를 실행 순서대로 합친 것입니다. 각 `# %%` 가 한 셀입니다.
- 입력: Hugging Face `LDCC/korag` (qa 설정 + sources 파일 2개)
- 출력: Drive `MyDrive/project4_data/` 의 train.jsonl, dev.jsonl, final_eval.jsonl, data_card.json
- 주의: transformers를 import하므로 Unsloth 학습과 같은 세션에서 돌리지 마세요 (import 순서 오류가 났습니다).
- 다시 돌리면 같은 이름의 파일이 덮어써집니다. 팀 공용 파일이 바뀌므로 함부로 돌리지 마세요.
"""

# %% [0] 설치 (Colab 셀)
# !pip install -q datasets pymupdf

# %% [1] 법률 질문 확인: 튜터 가이드의 숫자(2,324문항 84문서 / 287문항 19문서)와 대조
from datasets import load_dataset
from collections import Counter

qa = load_dataset("LDCC/korag", "qa")
tr, va = qa["train"], qa["validation"]

cnt_tr = Counter(tr["category"]); cnt_va = Counter(va["category"])
print("category (train):", cnt_tr)
print("category (validation):", cnt_va)
LAW = [c for c, n in cnt_tr.items() if n == 2324]
assert len(LAW) == 1, "가이드의 2,324문항과 맞는 category가 하나가 아닙니다. 위 출력을 확인하세요"
LAW = LAW[0]
print("법률 category 이름:", LAW)

tr_law = tr.filter(lambda x: x["category"] == LAW)
va_law = va.filter(lambda x: x["category"] == LAW)
s_tr, s_va = set(tr_law["source"]), set(va_law["source"])
print("법률 질문 수:", len(tr_law), len(va_law), "(가이드: 2,324 / 287)")
print("법률 문서 수:", len(s_tr), len(s_va), "(가이드: 84 / 19) | 겹치는 문서:", len(s_tr & s_va))
print("pages 최솟값:", min(min(p) for p in tr_law["pages"]), "(가이드: 1부터 시작)")
print("질문당 근거 페이지 수:", Counter(len(p) for p in tr_law["pages"]))

for name, ds in [("train", tr_law), ("validation", va_law)]:
    c = Counter(ds["source"])
    print(f"\n[{name}] 문서별 질문 수 상위 5")
    for s, n in c.most_common(5): print(f"  {n:4d}  {s}")

# %% [2] 법률 PDF 받기 (튜터 가이드가 알려 준 sources 파일 2개만)
import pymupdf as fitz, io, pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

files = {"train": "sources/train-00008-of-00009.parquet",
         "validation": "sources/validation-00001-of-00002.parquet"}
docs, dup, diff = {}, Counter(), 0
for split, fn in files.items():
    path = hf_hub_download("LDCC/korag", fn, repo_type="dataset")
    rows = pq.read_table(path, columns=["name", "category", "content"]).to_pylist()
    print(split, "행 수:", len(rows), "| category:", Counter(r["category"] for r in rows))
    for r in rows:
        if r["name"] in docs:                      # 파일명 기준 중복 제거
            dup[r["name"]] += 1
            if docs[r["name"]] != r["content"]: diff += 1
            continue
        docs[r["name"]] = r["content"]
print("고유 PDF 수:", len(docs), "| 중복으로 건너뛴 파일:", sum(dup.values()), "건 | 내용이 다른 중복:", diff, "건")
need = s_tr | s_va
missing = need - set(docs)
print("질문이 가리키는 문서:", len(need), "| PDF를 못 찾은 문서:", len(missing), list(missing)[:3])

def page_text(name, page):                         # page는 1부터
    d = fitz.open(stream=docs[name], filetype="pdf")
    return d[page - 1].get_text() if 1 <= page <= len(d) else None

ex = tr_law[0]
print("\n질문:", ex["question"]["content"])
print("정답:", ex["answer"])
print("source:", ex["source"], "| pages:", ex["pages"])
for p in ex["pages"]:
    t = page_text(ex["source"], p)
    print(f"--- p.{p} (앞 400자) ---\n", t[:400] if t else t)

# %% [2-보완] 질문이 없는 법률 PDF와 내용이 같은 PDF 확인
import hashlib
law_names = set()
for split, fn in files.items():
    path = hf_hub_download("LDCC/korag", fn, repo_type="dataset")
    t = pq.read_table(path, columns=["name", "category"]).to_pylist()
    law_names |= {r["name"] for r in t if r["category"] == LAW}
print("법률 PDF:", len(law_names), "| 질문이 가리키는 문서:", len(need))
print("질문이 없는 법률 PDF:", sorted(law_names - need))
h = Counter(hashlib.md5(docs[n]).hexdigest() for n in law_names)
print("내용이 같은 법률 PDF 묶음:", sum(1 for v in h.values() if v > 1))

# %% [3] 지문 만들기 + 튜터 필터(문맥 2,500토큰 이하, 정답 2글자 조각 겹침 0.6 이상) + 상한 표
import re, statistics
from collections import Counter
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("unsloth/Qwen3-14B-unsloth-bnb-4bit")

_open = {}
def get_doc(name):
    if name not in _open:
        _open[name] = fitz.open(stream=docs[name], filetype="pdf")
    return _open[name]

def get_context(name, pages):
    d = get_doc(name)
    parts = []
    for p in sorted(pages):
        if 1 <= p <= len(d):                       # 페이지 번호는 1부터
            t = d[p - 1].get_text()
            t = re.sub(r"[ \t]+\n", "\n", t)
            t = re.sub(r"\n{3,}", "\n\n", t).strip()
            parts.append(t)
    return "\n\n".join(parts)

def bigrams(s):                                    # 공백을 뺀 2글자 조각 집합
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}

def build(ds, split):
    out, cache, bad = [], {}, 0
    for ex in ds:
        key = (ex["source"], tuple(sorted(ex["pages"])))
        if key not in cache:
            n_pages = len(get_doc(key[0]))
            ctx = get_context(*key)
            cache[key] = (ctx, len(tok(ctx, add_special_tokens=False)["input_ids"]), bigrams(ctx),
                          any(not (1 <= p <= n_pages) for p in key[1]))
        ctx, ntok, bg, oob = cache[key]
        bad += oob
        a = bigrams(ex["answer"])
        ov = len(a & bg) / len(a) if a else 0.0
        out.append(dict(id=ex["id"], split=split, source=ex["source"], pages=list(ex["pages"]),
                        question=ex["question"]["content"], type=ex["question"]["type"],
                        answer=ex["answer"], context=ctx, ctx_tokens=ntok, overlap=round(ov, 4)))
    print(f"[{split}] 범위 밖 페이지가 있는 문항: {bad}")
    return out

tr_all = build(tr_law, "train")
va_all = build(va_law, "validation")

def stats(rows, name):
    ov = [r["overlap"] for r in rows]; tk = [r["ctx_tokens"] for r in rows]
    q = statistics.quantiles(tk, n=10)
    print(f"[{name}] {len(rows)}문항 | 겹침 0.6 미만 {sum(o < 0.6 for o in ov)/len(ov):.1%} (튜터: 14%) | "
          f"문맥 토큰 중앙 {int(statistics.median(tk))}, 90% {int(q[8])}, 최대 {max(tk)} | 2,500 초과 {sum(t > 2500 for t in tk)/len(tk):.1%}")
stats(tr_all, "train"); stats(va_all, "validation")

OV_MIN, TOK_MAX = 0.6, 2500
ok = lambda r: r["overlap"] >= OV_MIN and r["ctx_tokens"] <= TOK_MAX
tr_ok = [r for r in tr_all if ok(r)]
va_ok = [r for r in va_all if ok(r)]
print(f"\n필터 통과: train {len(tr_ok)} (튜터 1,995) | validation {len(va_ok)} (튜터 245)")

for name, rows in [("train", tr_ok), ("validation", va_ok)]:
    c = Counter(r["source"] for r in rows)
    print(f"\n[{name}] 통과 문서 {len(c)}개, 문서별 상위 5")
    for s, n in c.most_common(5):
        print(f"  {n:4d}  {s}")
    print("  문서당 상한 N → 남는 문항 수")
    for N in [5, 10, 15, 20, 30, 50, 100]:
        print(f"    N={N:3d}: {sum(min(n, N) for n in c.values()):5d}문항")

# %% [3-보완] 서빙 한도(max-model-len 2,048)를 위한 프롬프트 길이 어림
for r in tr_all + va_all:       # 프롬프트 어림 = 문맥 + 질문 + 템플릿 약 60토큰
    r["approx_prompt"] = r["ctx_tokens"] + len(tok(r["question"], add_special_tokens=False)["input_ids"]) + 60
for LIM in [1500, 1800, 2048, 2500]:
    t = sum(1 for r in tr_all if r["overlap"] >= OV_MIN and r["approx_prompt"] <= LIM)
    v = sum(1 for r in va_all if r["overlap"] >= OV_MIN and r["approx_prompt"] <= LIM)
    print(f"프롬프트 ≤ {LIM}: train {t}문항, validation {v}문항")

# %% [4] 상한 적용, 개발/최종평가 분할, 저장
import json, random, os
from google.colab import drive
drive.mount('/content/drive')
OUT = "/content/drive/MyDrive/project4_data"
os.makedirs(OUT, exist_ok=True)

SEED = 3407
CAP_DEFAULT = None   # 사례집 외 문서는 상한 없이 전부 사용
CAP_DOC = {"2023_상반기_법령해석사례집(상).pdf": 100}   # 사례집만 상한 (실제 사용값: 100)
CAP_EVAL = 10        # 튜터 권고: 문서당 10개
FINAL_TARGET = 30    # 최종 평가 최소 문항 수 (발제문: 20개 이상)
PROMPT_MAX = 1800    # 서빙 한도 2,048에서 답변 자리를 남기기 위한 프롬프트 상한

n0 = (len(tr_ok), len(va_ok))
tr_ok = [r for r in tr_ok if r["approx_prompt"] <= PROMPT_MAX]
va_ok = [r for r in va_ok if r["approx_prompt"] <= PROMPT_MAX]
print(f"프롬프트 ≤ {PROMPT_MAX} 적용: train {n0[0]} → {len(tr_ok)}, validation {n0[1]} → {len(va_ok)}")

def cap_per_doc(rows, caps, default, seed):
    rng = random.Random(seed)
    by = {}
    for r in sorted(rows, key=lambda r: r["id"]):   # id 정렬 + 시드 고정 → 항상 같은 결과
        by.setdefault(r["source"], []).append(r)
    out = []
    for s in sorted(by):
        g = by[s]
        cap = caps.get(s, default)          # 문서별 상한이 없으면 기본값, None이면 전부 사용
        out += g if cap is None else rng.sample(g, min(cap, len(g)))
    return out

train = cap_per_doc(tr_ok, CAP_DOC, CAP_DEFAULT, SEED)
ev = cap_per_doc(va_ok, {}, CAP_EVAL, SEED)

# 평가 문서를 문서 단위로 개발용 / 최종평가용으로 나눔
ev_docs = sorted({r["source"] for r in ev})
random.Random(SEED).shuffle(ev_docs)
final_docs, n = set(), 0
for s in ev_docs:
    if n >= FINAL_TARGET: break
    final_docs.add(s)
    n += sum(r["source"] == s for r in ev)
final = [r for r in ev if r["source"] in final_docs]
dev = [r for r in ev if r["source"] not in final_docs]

assert len(final) >= 20 and len(dev) > 0, "최종 평가 20문항 이상, 개발 1문항 이상이 되도록 FINAL_TARGET 또는 CAP_EVAL을 조정하세요"
assert not ({r["source"] for r in train} & {r["source"] for r in ev}), "train과 평가 문서가 겹칩니다"

for r in train + dev + final:      # 학습 토큰 어림 (문맥 + 질문 + 답변 + 템플릿 약 60)
    r["approx_tokens"] = r["ctx_tokens"] + len(tok(r["question"] + r["answer"], add_special_tokens=False)["input_ids"]) + 60

counts = {}
for name, rows in [("train", train), ("dev", dev), ("final_eval", final)]:
    with open(f"{OUT}/{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    c = Counter(r["source"] for r in rows)
    counts[name] = dict(questions=len(rows), docs=len(c), max_doc_share=round(max(c.values()) / len(rows), 3),
                        approx_tokens=sum(r["approx_tokens"] for r in rows))
    print(f"{name:10s}: {len(rows):4d}문항 / {len(c):2d}개 문서 | 최대 문서 비중 {max(c.values())/len(rows):.0%} | 어림 토큰 {counts[name]['approx_tokens']:,}")

card = dict(seed=SEED, cap_default=CAP_DEFAULT, cap_doc=CAP_DOC, cap_eval=CAP_EVAL, final_target=FINAL_TARGET,
            overlap_min=OV_MIN, ctx_tokens_max=TOK_MAX, prompt_max=PROMPT_MAX, page_base=1,
            tokenizer="unsloth/Qwen3-14B-unsloth-bnb-4bit", counts=counts)
json.dump(card, open(f"{OUT}/data_card.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

tot = counts["train"]["approx_tokens"]
print(f"\n학습 1 epoch 어림 시간(6스텝 속도로 외삽): QLoRA {tot/569/3600:.1f}시간, DoRA {tot/217/3600:.1f}시간")
print("저장 위치:", OUT)
