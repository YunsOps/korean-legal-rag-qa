"""검색 평가: 검색 API(app/search_api.py)가 Qdrant에서 가져와 모델에 준 청크로 ② Page Hit@k, ③ Context Precision

정답 source·pages와 답변 생성 단계가 돌려준 출처(순위·파일명·쪽)를 비교함 (LLM 없음, Qdrant 직접 조회 없음).
④ Context Recall은 LLM 판정이라 judge.py에 있음. k는 API가 돌려준 개수(현재 limit=3)까지만 계산.
"""

from langfuse import Evaluation

from evaluation import metrics

TOP_KS = (1, 2, 3, 5, 10)  # 설계안의 k 후보


def evaluate(case: dict) -> list[Evaluation]:
    """평가 함수: 순위별 정답 쪽 여부로 Hit@k·Precision@k (채점 이유에 순위별 출처)"""
    sources, source, pages = case["sources"], case["source"], case["pages"]
    flags = metrics.relevance_flags(sources, source, pages)
    k = max(len(flags), 1)
    scores = {f"page_hit@{n}": metrics.hit_at_k(flags, n) for n in sorted({*(n for n in TOP_KS if n <= k), k})}
    scores[f"context_precision@{k}"] = metrics.precision_at_k(flags, k)
    scores[f"context_precision_ranked@{k}"] = metrics.ranked_context_precision(flags, k)
    reason = describe(sources, source, pages)
    return [Evaluation(name=name, value=value, comment=reason if name == "page_hit@1" else None)
            for name, value in scores.items()]


def describe(sources: list[dict], source: str, pages: list[int]) -> str:
    """순위별 출처와 정답 여부 (✓ 정답 쪽, △ 같은 PDF 다른 쪽, ✗ 다른 PDF)"""
    gold = set(pages)
    lines = [f"정답: {source} · {', '.join(map(str, sorted(gold)))}쪽"]
    for s in sources:
        mark = ("✓" if s["page"] in gold else "△") if s["source"] == source else "✗"
        lines.append(f"{s['rank']}. {mark} {s['source']} · {s['page']}쪽")
    return "\n".join(lines)
