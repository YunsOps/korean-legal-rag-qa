"""운영 평가: ⑧ Token, ⑨ TTFT, ⑩ Latency (⑪ VRAM은 원격 엔드포인트라 서빙 서버에서 확인)

시간·토큰은 답변 생성 함수(experiment.generate)가 생성하면서 잰 값을 씀.
TTFT = 검색 + 첫 답변 토큰까지, Latency = 검색 + 생성 끝까지 (설계안 정의).
"""

from langchain_core.callbacks import BaseCallbackHandler
from langfuse import Evaluation

from evaluation import metrics


class UsageCollector(BaseCallbackHandler):
    """모델 호출이 끝날 때 응답의 토큰 사용량을 모음 (엔드포인트가 사용량을 주지 않으면 None)"""

    def __init__(self):
        self.usage = []

    def on_llm_end(self, response, **kwargs) -> None:
        for generation in (g for generations in response.generations for g in generations):
            usage = getattr(getattr(generation, "message", None), "usage_metadata", None)
            if usage:
                self.usage.append(usage)

    def totals(self) -> dict:
        if not self.usage:
            return {"input": None, "output": None}
        return {key: sum(u.get(f"{key}_tokens", 0) for u in self.usage) for key in ("input", "output")}


def evaluate(case: dict) -> list[Evaluation]:
    """평가 함수: 문항 하나의 시간·토큰 (값이 없는 지표는 뺌)"""
    timing, tokens = case["timing"], case["tokens"]
    values = {
        "ttft_s": timing.get("ttft_s"),
        "latency_s": timing.get("latency_s"),
        "retrieval_s": timing.get("retrieval_s"),
        "input_tokens": tokens.get("input"),
        "output_tokens": tokens.get("output"),
    }
    return [Evaluation(name=name, value=float(value)) for name, value in values.items() if value is not None]


def summarize_run(*, item_results, **kwargs) -> list[Evaluation]:
    """실험 평가: ⑨ TTFT·⑩ Latency의 p50·p95 (평균은 Langfuse가 점수별로 보여 줌)"""
    evaluations = []
    for key in ("ttft", "latency"):
        s = metrics.summarize(r.output["timing"].get(f"{key}_s") for r in item_results if isinstance(r.output, dict))
        evaluations += [Evaluation(name=f"{key}_{q}_s", value=s[q], comment=f"{s['n']}문항")
                        for q in ("p50", "p95") if s[q] is not None]
    return evaluations
