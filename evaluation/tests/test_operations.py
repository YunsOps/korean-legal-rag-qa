"""운영 평가: 문항별 시간·토큰 점수, 실험 전체 p50·p95"""

import unittest
from types import SimpleNamespace

from evaluation import operations


class OperationsTest(unittest.TestCase):
    def test_item_scores_skip_missing(self):
        case = {"timing": {"retrieval_s": 0.1, "ttft_s": 0.5, "latency_s": 2.0}, "tokens": {"input": None, "output": None}}
        scores = {e.name: e.value for e in operations.evaluate(case)}
        self.assertEqual(scores, {"ttft_s": 0.5, "latency_s": 2.0, "retrieval_s": 0.1})

    def test_run_percentiles(self):
        results = [SimpleNamespace(output={"timing": {"ttft_s": t, "latency_s": t * 2}}) for t in (1.0, 2.0, 3.0, 4.0, 5.0)]
        results.append(SimpleNamespace(output="Error: timeout"))  # 실패한 문항은 건너뜀
        scores = {e.name: e.value for e in operations.summarize_run(item_results=results)}
        self.assertEqual(scores["ttft_p50_s"], 3.0)
        self.assertAlmostEqual(scores["ttft_p95_s"], 4.8)
        self.assertEqual((scores["latency_p50_s"], scores["latency_p95_s"]), (6.0, 9.6))


if __name__ == "__main__":
    unittest.main()
