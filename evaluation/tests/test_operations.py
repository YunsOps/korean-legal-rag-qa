"""운영 평가: 문항별 시간·토큰 점수, 실험 전체 p50·p95"""

import unittest
from types import SimpleNamespace

from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, LLMResult

from evaluation import operations


class OperationsTest(unittest.TestCase):
    def test_item_scores_skip_missing(self):
        case = {"timing": {"retrieval_s": 0.1, "ttft_s": 0.5, "latency_s": 2.0}, "tokens": {"input": None, "output": None}}
        scores = {e.name: e.value for e in operations.evaluate(case)}
        self.assertEqual(scores, {"ttft_s": 0.5, "latency_s": 2.0, "retrieval_s": 0.1})

    def test_item_scores_include_vram_from_serving_server(self):
        case = {"timing": {}, "tokens": {}, "memory": {"gpu_memory_peak_mib": 30512.0, "torch_extra_peak_mib": 412.0}}
        scores = {e.name: e.value for e in operations.evaluate(case)}
        self.assertEqual(scores, {"gpu_memory_peak_mib": 30512.0, "torch_extra_peak_mib": 412.0})

    def test_run_vram_max_includes_paraphrase_generations(self):
        """실험 전체 VRAM은 원 질문 답과 패러프레이즈 답 생성 모두 중 최댓값 (값이 없는 생성은 건너뜀)"""
        def mem(gpu, extra):
            return {"gpu_memory_peak_mib": gpu, "torch_extra_peak_mib": extra}

        results = [
            SimpleNamespace(output={"timing": {}, "memory": mem(30000.0, 300.0),
                                    "paraphrases": [{"memory": mem(31000.0, 900.0)}, {"memory": mem(None, None)}]}),
            SimpleNamespace(output={"timing": {}, "memory": mem(30500.0, 400.0)}),
        ]
        scores = {e.name: e for e in operations.summarize_run(item_results=results)}
        self.assertEqual(scores["gpu_memory_peak_max_mib"].value, 31000.0)
        self.assertEqual(scores["torch_extra_peak_max_mib"].value, 900.0)
        self.assertEqual(scores["gpu_memory_peak_max_mib"].comment, "답변 생성 3회 중 최대")

    def test_no_vram_scores_when_endpoint_sends_none(self):
        results = [SimpleNamespace(output={"timing": {"ttft_s": 1.0, "latency_s": 2.0}})]
        names = {e.name for e in operations.summarize_run(item_results=results)}
        self.assertFalse(any("peak" in name for name in names))

    def test_collector_reads_metrics_from_response_metadata(self):
        """서빙 서버의 metrics 중 VRAM 두 값만 숫자로 받고, 호출이 여러 번이면 최댓값"""
        collector = operations.UsageCollector()

        def end(metrics):
            message = AIMessage(content="답", response_metadata={"metrics": metrics})
            collector.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]))

        end({"gpu_memory_peak_mib": 30000, "torch_extra_peak_mib": 512.5, "other": 1})
        end({"gpu_memory_peak_mib": 29000, "torch_extra_peak_mib": "n/a"})
        self.assertEqual(collector.memory(), {"gpu_memory_peak_mib": 30000.0, "torch_extra_peak_mib": 512.5})
        self.assertEqual(operations.UsageCollector().memory(), {"gpu_memory_peak_mib": None, "torch_extra_peak_mib": None})

    def test_endpoint_model_keeps_metrics_from_last_stream_chunk(self):
        """기본 ChatOpenAI가 버리는 스트림 조각의 metrics를 응답 메타데이터에 남김 (마지막 사용량 조각 모양)"""
        model = operations.EndpointChatOpenAI(model="m", api_key="test-token", base_url="https://hf.invalid/v1")
        chunk = {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                 "metrics": {"gpu_memory_peak_mib": 30512, "torch_extra_peak_mib": 412}}
        result = model._convert_chunk_to_generation_chunk(chunk, AIMessageChunk, {})
        self.assertEqual(result.message.response_metadata["metrics"], chunk["metrics"])
        self.assertEqual(result.message.usage_metadata["input_tokens"], 10)

    def test_run_percentiles(self):
        results = [SimpleNamespace(output={"timing": {"ttft_s": t, "latency_s": t * 2}}) for t in (1.0, 2.0, 3.0, 4.0, 5.0)]
        results.append(SimpleNamespace(output="Error: timeout"))  # 실패한 문항은 건너뜀
        scores = {e.name: e.value for e in operations.summarize_run(item_results=results)}
        self.assertEqual(scores["ttft_p50_s"], 3.0)
        self.assertAlmostEqual(scores["ttft_p95_s"], 4.8)
        self.assertEqual((scores["latency_p50_s"], scores["latency_p95_s"]), (6.0, 9.6))


if __name__ == "__main__":
    unittest.main()
