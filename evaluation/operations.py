"""운영 평가: ⑧ Token, ⑨ TTFT, ⑩ Latency, ⑪ VRAM

시간·토큰은 답변 생성 함수(experiment.generate)가 생성하면서 잰 값을 씀.
TTFT = 검색 + 첫 답변 토큰까지, Latency = 검색 + 생성 끝까지 (설계안 정의).
VRAM은 HF 서빙 서버가 스트림 마지막 조각의 metrics로 돌려준 값을 그대로 기록함 (MiB)
  - gpu_memory_peak_mib: 생성 중 약 50ms마다 관측한 GPU 전체 메모리 사용량의 최댓값
  - torch_extra_peak_mib: 요청 직전보다 PyTorch의 GPU 메모리 할당량이 최대 몇 MiB 늘었는지
"""

from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI
from langfuse import Evaluation

from evaluation import metrics

# 서빙 서버가 응답 metrics에 싣는 VRAM 지표 (Langfuse 점수·CSV 열 이름도 같음)
VRAM_KEYS = ("gpu_memory_peak_mib", "torch_extra_peak_mib")


class EndpointChatOpenAI(ChatOpenAI):
    """HF 서빙 서버가 마지막 스트림 조각에 붙인 metrics(VRAM)를 응답 메타데이터에 보존 (main.py의 서비스 모델과 같은 방식).
    기본 ChatOpenAI는 OpenAI 규격 밖 필드인 metrics를 버림"""

    def _convert_chunk_to_generation_chunk(self, chunk, default_chunk_class, base_generation_info):
        result = super()._convert_chunk_to_generation_chunk(chunk, default_chunk_class, base_generation_info)
        if result is not None and isinstance(chunk.get("metrics"), dict):
            result.message.response_metadata["metrics"] = chunk["metrics"]
        return result


class UsageCollector(BaseCallbackHandler):
    """모델 호출이 끝날 때 응답의 토큰 사용량과 VRAM 지표를 모음 (엔드포인트가 주지 않으면 None)"""

    def __init__(self):
        self.usage = []
        self.vram = []

    def on_llm_end(self, response, **kwargs) -> None:
        for generation in (g for generations in response.generations for g in generations):
            message = getattr(generation, "message", None)
            usage = getattr(message, "usage_metadata", None)
            if usage:
                self.usage.append(usage)
            reported = (getattr(message, "response_metadata", None) or {}).get("metrics") or {}
            values = {key: float(reported[key]) for key in VRAM_KEYS
                      if isinstance(reported.get(key), (int, float)) and not isinstance(reported.get(key), bool)}
            if values:
                self.vram.append(values)

    def totals(self) -> dict:
        if not self.usage:
            return {"input": None, "output": None}
        return {key: sum(u.get(f"{key}_tokens", 0) for u in self.usage) for key in ("input", "output")}

    def memory(self) -> dict:
        """이번 생성의 VRAM 지표 (호출이 여러 번이면 최댓값, 없으면 None)"""
        return {key: max((v[key] for v in self.vram if key in v), default=None) for key in VRAM_KEYS}


def evaluate(case: dict) -> list[Evaluation]:
    """평가 함수: 문항 하나(원 질문 답)의 시간·토큰·VRAM (값이 없는 지표는 뺌)"""
    timing, tokens, memory = case["timing"], case["tokens"], case.get("memory") or {}
    values = {
        "ttft_s": timing.get("ttft_s"),
        "latency_s": timing.get("latency_s"),
        "retrieval_s": timing.get("retrieval_s"),
        "input_tokens": tokens.get("input"),
        "output_tokens": tokens.get("output"),
        **{key: memory.get(key) for key in VRAM_KEYS},
    }
    return [Evaluation(name=name, value=float(value)) for name, value in values.items() if value is not None]


def summarize_run(*, item_results, **kwargs) -> list[Evaluation]:
    """실험 평가: ⑨ TTFT·⑩ Latency의 p50·p95 (평균은 Langfuse가 점수별로 보여 줌),
    ⑪ VRAM은 원 질문·패러프레이즈 답변 생성 전체 중 최댓값"""
    evaluations = []
    outputs = [r.output for r in item_results if isinstance(r.output, dict)]
    for key in ("ttft", "latency"):
        s = metrics.summarize(o["timing"].get(f"{key}_s") for o in outputs)
        evaluations += [Evaluation(name=f"{key}_{q}_s", value=s[q], comment=f"{s['n']}문항")
                        for q in ("p50", "p95") if s[q] is not None]
    generations = [o.get("memory") or {} for o in outputs]
    generations += [p.get("memory") or {} for o in outputs for p in o.get("paraphrases", [])]
    for key in VRAM_KEYS:
        values = [g[key] for g in generations if g.get(key) is not None]
        if values:
            evaluations.append(Evaluation(name=f"{key.removesuffix('_mib')}_max_mib", value=max(values),
                                          comment=f"답변 생성 {len(values)}회 중 최대"))
    return evaluations
