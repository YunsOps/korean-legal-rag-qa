"""검색 평가: 모델에 전달한 7개 청크 기준 Page Hit@k 및 Context Precision 계산.

정답 source·pages와 답변 생성 단계가 돌려준 출처(순위·파일명·쪽)를 비교함 (LLM 없음, Qdrant 직접 조회 없음).
검색 수 = 모델 입력 수 = 공통 설정의 RETRIEVAL_K.
- Hit@1~7: 상위 k개 안에 정답 페이지 포함 여부
- Context Precision@3·@5: 기존 실험과 비교할 상위 구간 지표 유지
- Context Precision@7: 모델에 전달한 전체 근거 기준
④ Context Recall은 judge.py에서 모델에 전달한 전체 지문으로 판정.
"""

from langfuse import Evaluation

from app.rag_config import RETRIEVAL_K
from evaluation import metrics

TOP_KS = tuple(range(1, RETRIEVAL_K + 1))
PRECISION_KS = tuple(sorted({3, 5, RETRIEVAL_K}))


def evaluate(case: dict) -> list[Evaluation]:
    """순위별 정답 페이지 여부에 따른 검색 지표 및 출처 기록."""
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
