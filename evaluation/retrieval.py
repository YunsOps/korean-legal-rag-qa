"""검색 평가: 검색 API(app/search_api.py)가 Qdrant에서 가져와 모델에 준 5개 청크로 ② Page Hit@k, ③ Context Precision

정답 source·pages와 답변 생성 단계가 돌려준 출처(순위·파일명·쪽)를 비교함 (LLM 없음, Qdrant 직접 조회 없음).
검색 수 = 모델 입력 수 = 검색 API 기본값(5).
- Hit@1~5: 상위 k개 안에 정답 쪽이 있는지
- Context Precision@5: 모델이 받은 5개 기준
- Context Precision@3: 상위 3개 기준 (3개를 쓰던 이전 실행과 비교용)
④ Context Recall은 LLM 판정이라 judge.py에 있음 (모델이 받은 5개 지문 기준).
"""

from langfuse import Evaluation

from evaluation import metrics

TOP_KS = (1, 2, 3, 4, 5)  # Hit@k를 재는 k
PRECISION_KS = (3, 5)  # 3 = 이전 실행과 비교용, 5 = 모델 입력 전체


def evaluate(case: dict) -> list[Evaluation]:
    """평가 함수: 순위별 정답 쪽 여부로 Hit@1~5·Precision@3·@5 (채점 이유에 순위별 출처)"""
    sources, source, pages = case["sources"], case["source"], case["pages"]
    flags = metrics.relevance_flags(sources, source, pages)
    scores = {f"page_hit@{k}": metrics.hit_at_k(flags, k) for k in TOP_KS}
    for k in PRECISION_KS:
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
