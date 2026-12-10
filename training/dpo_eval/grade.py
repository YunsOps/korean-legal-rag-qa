"""SFT·DPO 생성 결과를 팀 평가 함수로 로컬 채점하고 비교 요약을 만듦.

팀 서버(Langfuse 포함)가 내려가 있어 Experiment로 남기지 않고 추적도 끔. 채점 함수와 판정 모델(.env의 JUDGE_*)은 팀 평가와 같음.
- 검색: evaluation/retrieval.py (두 모델이 같은 검색 지문을 받으므로 한 번만)
- 생성: evaluation/judge.py 5개 지표 + evaluation/robustness.py (패러프레이즈 3개 결론 일치)
- 거절해야 할 질문: 원 질문의 검색 지문 7개에 정답 쪽이 없는 문항. 지문만 근거로 답하라는 지시라 "확인할 수 없다"가 기대 답
- D(날조): faithfulness(답의 주장 중 지문이 뒷받침하는 비율) < 1인 답, 12-07 실행에서 D 오답이었던 문항

실행 (프로젝트 루트): uv run python -m training.dpo_eval.grade <gen_sft.jsonl·gen_dpo.jsonl이 있는 폴더>
"""

import os

os.environ["LANGFUSE_TRACING_ENABLED"] = "false"   # 팀 Langfuse에 기록하지 않음 (import 전에 설정)

import csv
import json
import re
import sys
import time
from pathlib import Path

from evaluation import judge, retrieval, robustness
from evaluation.data import load_env

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = ("sft", "dpo")
JUDGE_METRICS = ("answer_correctness", "answer_completeness", "context_recall", "faithfulness", "answer_relevance")
REFUSAL = re.compile(r"확인할 수 없|확인되지 않|찾을 수 없|나와 있지 않|명시되어 있지 않|언급되어 있지 않|포함되어 있지 않|알 수 없|근거가 (?:없|부족)")


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def is_refusal(answer: str) -> bool:
    """답 첫 문장이 지문에서 확인할 수 없다는 내용인지 (결론 먼저 쓰는 형식 기준)"""
    first = re.split(r"(?<=[.다])\s", answer.strip(), maxsplit=1)[0]
    return bool(REFUSAL.search(first))


def grade(prompts, gens, error_types):
    """모델 하나의 33문항 채점 → 문항별 행"""
    by_key = {(g["id"], g["kind"]): g for g in gens}
    rows = []
    for n, p in enumerate(q for q in prompts if q["kind"] == "original"):
        paras = [q for q in prompts if q["id"] == p["id"] and q["kind"] != "original"]
        case = {**p, "answer": by_key[(p["id"], "original")]["answer"],
                "paraphrases": [{"question": q["question"], "answer": by_key[(q["id"], q["kind"])]["answer"]} for q in paras]}
        evaluations = judge.evaluate(case) + robustness.evaluate(case) + retrieval.evaluate(case)
        scores = {e.name: e.value for e in evaluations}
        row = {"id": p["id"], "type": p["type"], "error_type_1207": error_types.get(int(p["id"]), ""),
               "gold_in_top7": scores["page_hit@7"], "question": p["question"], "expected_answer": p["expected_answer"],
               "answer": case["answer"], "refusal": is_refusal(case["answer"]),
               "gen_tokens": by_key[(p["id"], "original")]["gen_tokens"], "ended": by_key[(p["id"], "original")]["ended"],
               **{m: scores.get(m) for m in (*JUDGE_METRICS, "robustness")},
               **{f"{e.name}_reason": e.comment for e in evaluations if e.comment and e.name in (*JUDGE_METRICS, "robustness")}}
        missing = [m for m in (*JUDGE_METRICS, "robustness") if row[m] is None]
        if missing:
            print(f"  [판정 누락] {p['id']}: {missing}")
        rows.append(row)
        print(f"\r  {n + 1}/33문항", end="", flush=True)
    print()
    return rows


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summarize(rows):
    refuse = [r for r in rows if not r["gold_in_top7"]]
    answerable = [r for r in rows if r["gold_in_top7"]]
    d_items = [r for r in rows if r["error_type_1207"] == "D"]
    return {
        "n": len(rows),
        **{m: mean(r[m] for r in rows) for m in (*JUDGE_METRICS, "robustness")},
        "faithfulness_lt1": sum(r["faithfulness"] is not None and r["faithfulness"] < 1 for r in rows),
        "refusal_needed": {"n": len(refuse), "refused": sum(r["refusal"] for r in refuse),
                           "faithfulness": mean(r["faithfulness"] for r in refuse)},
        "answerable": {"n": len(answerable), "refused": sum(r["refusal"] for r in answerable),
                       "answer_correctness": mean(r["answer_correctness"] for r in answerable)},
        "d_items_1207": {"n": len(d_items), "faithfulness": mean(r["faithfulness"] for r in d_items),
                         "answer_correctness": mean(r["answer_correctness"] for r in d_items)},
        "avg_gen_tokens": mean(r["gen_tokens"] for r in rows),
        "not_ended": sum(not r["ended"] for r in rows),
    }


def main():
    gen_dir = Path(sys.argv[1])
    load_env()
    assert os.environ.get("JUDGE_MODEL"), "JUDGE_MODEL이 없으면 SERVICE_MODEL(팀 엔드포인트)이 채점하게 됩니다"
    prompts = read_jsonl(HERE / "final_prompts.jsonl")
    error_types = {int(r["korag_id"]): r["유형"] for r in csv.DictReader(
        open(ROOT / "training" / "dpo" / "error_distribution.csv", encoding="utf-8-sig"))}
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    summary = {"judge": judge.model_name(), "prompts": "training/dpo_eval/final_prompts.jsonl"}
    all_rows = {}
    for tag in MODELS:
        gens = read_jsonl(gen_dir / f"gen_{tag}.jsonl")
        assert {(g["id"], g["kind"]) for g in gens} == {(p["id"], p["kind"]) for p in prompts}, f"gen_{tag}의 질문이 입력과 다릅니다"
        print(f"[{tag}] 채점 (판정 모델 {judge.model_name()})")
        rows = all_rows[tag] = grade(prompts, gens, error_types)
        path = out_dir / f"{tag}-robust-final-{stamp}.csv"
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
        summary[tag] = summarize(rows)
        print(f"[{tag}] CSV {path.relative_to(ROOT)}")
    summary["per_item"] = [{"id": s["id"], "gold_in_top7": s["gold_in_top7"], "error_type_1207": s["error_type_1207"],
                            **{f"{tag}_{m}": all_rows[tag][i][m] for tag in MODELS
                               for m in ("answer_correctness", "answer_completeness", "faithfulness", "robustness", "refusal")}}
                           for i, s in enumerate(all_rows["sft"])]
    path = out_dir / f"summary-robust-final-{stamp}.json"
    json.dump(summary, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: summary[k] for k in ("judge", *MODELS)}, ensure_ascii=False, indent=1))
    print("요약:", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
