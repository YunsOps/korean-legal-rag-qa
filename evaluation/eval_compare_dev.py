import json, re
OUT = "/content/drive/MyDrive/project4_dora"
def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]
base = {r["id"]: r for r in load(f"{OUT}/gen_dev_base.jsonl")}
DORA_TAG = "dora_1ep"   # 비교할 DoRA 결과 이름표 (0.25 epoch 결과는 "dora")
dora = {r["id"]: r for r in load(f"{OUT}/gen_dev_{DORA_TAG}.jsonl")}
assert base.keys() == dora.keys(), "두 파일의 문항이 다릅니다"

def bg(s):
    s = re.sub(r"\s+", "", s)
    return {s[i:i + 2] for i in range(len(s) - 1)}
def prf(pred, ref):
    p, r = bg(pred), bg(ref)
    if not p or not r: return 0.0, 0.0, 0.0
    i = len(p & r); pr, rc = i / len(p), i / len(r)
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)

rows = []
for k in base:
    b, d = prf(base[k]["generated"], base[k]["reference"]), prf(dora[k]["generated"], dora[k]["reference"])
    rows.append(dict(id=k, b=b, d=d, diff=d[2] - b[2]))
m = lambda xs: sum(xs) / len(xs)
print(f"문항 {len(rows)} | 임시 지표(2글자 조각 겹침, 튜터의 f1 계산 방식 확인 전 참고용)")
for name, idx in [("정밀도", 0), ("재현율", 1), ("F1", 2)]:
    print(f"  {name}: 기본 {m([r['b'][idx] for r in rows]):.3f} → DoRA {m([r['d'][idx] for r in rows]):.3f}")
print(f"평균 답변 길이: 기본 {m([len(base[k]['generated']) for k in base]):.0f}자 → DoRA {m([len(dora[k]['generated']) for k in dora]):.0f}자")
better = sum(r["diff"] > 0.02 for r in rows); worse = sum(r["diff"] < -0.02 for r in rows)
print(f"개선 {better} | 유지 {len(rows) - better - worse} | 악화 {worse}  (F1 차이 ±0.02 기준)")
rows.sort(key=lambda r: r["diff"])
for tag, r in [("가장 악화", rows[0]), ("가장 개선", rows[-1])]:
    k = r["id"]
    print(f"\n[{tag}] F1 {r['b'][2]:.2f} → {r['d'][2]:.2f}\n질문: {base[k]['question']}\n정답: {base[k]['reference']}\n기본: {base[k]['generated']}\nDoRA: {dora[k]['generated']}")
