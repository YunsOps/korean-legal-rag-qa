"""모델 호출 없이 계산하는 지표 함수

- 검색: ② Page Hit@k, ③ Context Precision (비율·RAGAS 순위 가중)
- 요약: 평균·p50·p95 (⑨ TTFT, ⑩ Latency)
- ⑪ VRAM: 모델을 직접 올린 프로세스(Colab 학습 등)의 최대 GPU 메모리
LLM 판정 지표(④⑤⑥·정확성·누락, ⑦ robustness(강건성))는 judge.py, robustness.py에 있음.
"""

import math
from collections.abc import Iterable, Mapping, Sequence


# ---------------------------------------------------------------------------
# 검색 품질
# ---------------------------------------------------------------------------
def relevance_flags(
    retrieved: Sequence[Mapping], source: str, pages: Iterable[int]
) -> list[bool]:
    """검색 결과 순서대로 정답 PDF의 정답 페이지인지 표시"""
    gold_pages = set(pages)
    return [
        bool(chunk) and chunk.get("source") == source and chunk.get("page") in gold_pages
        for chunk in retrieved
    ]


def hit_at_k(flags: Sequence[bool], k: int) -> float:
    """② 상위 k개 안에 정답 페이지가 하나라도 있으면 1, 없으면 0"""
    return float(any(flags[:k]))


def precision_at_k(flags: Sequence[bool], k: int) -> float:
    """③ 상위 k개 중 정답 페이지 청크의 비율 (가져온 개수가 k보다 적어도 분모는 k)"""
    if k <= 0:
        raise ValueError("k는 1 이상이어야 합니다.")
    return sum(flags[:k]) / k


def ranked_context_precision(flags: Sequence[bool], k: int) -> float:
    """③ RAGAS 방식 순위 가중 Context Precision

    관련 청크가 나온 순위마다 그 순위까지의 precision을 더하고 관련 청크 수로 나눔.
    관련 청크가 위쪽에 몰릴수록 1에 가깝고, 상위 k개에 하나도 없으면 0.
    """
    top = flags[:k]
    relevant = sum(top)
    if not relevant:
        return 0.0
    score = sum(precision_at_k(top, rank) for rank, flag in enumerate(top, start=1) if flag)
    return score / relevant


# ---------------------------------------------------------------------------
# 요약 통계
# ---------------------------------------------------------------------------
def percentile(values: Sequence[float], q: float) -> float:
    """선형 보간 백분위수 (q는 0~100, numpy 기본 방식과 같음)"""
    if not values:
        raise ValueError("빈 목록의 백분위수는 계산할 수 없습니다.")
    if not 0 <= q <= 100:
        raise ValueError("q는 0~100 사이여야 합니다.")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    low, high = math.floor(pos), math.ceil(pos)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def summarize(values: Iterable[float | None]) -> dict[str, float | int | None]:
    """None을 뺀 값의 개수·평균·p50·p95 (⑨⑩는 평균보다 p50·p95를 주로 봄)"""
    kept = [float(v) for v in values if v is not None]
    if not kept:
        return {"n": 0, "mean": None, "p50": None, "p95": None}
    return {
        "n": len(kept),
        "mean": sum(kept) / len(kept),
        "p50": percentile(kept, 50),
        "p95": percentile(kept, 95),
    }


# ---------------------------------------------------------------------------
# ⑪ VRAM
# ---------------------------------------------------------------------------
def peak_vram_gib() -> dict[str, float] | None:
    """현재 프로세스의 PyTorch 최대 GPU 메모리(GiB), GPU가 없으면 None

    모델을 직접 올린 프로세스(Colab 학습·로컬 서빙)에서만 의미가 있음.
    torch.cuda.reset_peak_memory_stats() 이후 구간의 최대값을 봄.
    """
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    gib = 1024**3
    return {
        "allocated_peak_gib": torch.cuda.max_memory_allocated() / gib,
        "reserved_peak_gib": torch.cuda.max_memory_reserved() / gib,
    }
