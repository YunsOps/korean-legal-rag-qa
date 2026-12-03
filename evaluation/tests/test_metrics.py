"""모델 호출 없는 지표 함수 시험 (실행: uv run python -m unittest discover -s evaluation/tests -t .)"""

import unittest

from evaluation import metrics

S = "법.pdf"


def chunk(page, source=S):
    return {"source": source, "page": page}


class RetrievalMetricsTest(unittest.TestCase):
    def setUp(self):
        # 순위: 오답, 정답(p3), 다른 문서의 같은 쪽, 정답(p5), 정답(p3 다른 청크)
        self.retrieved = [chunk(1), chunk(3), chunk(3, "다른.pdf"), chunk(5), chunk(3)]
        self.flags = metrics.relevance_flags(self.retrieved, S, [3, 5, 9])

    def test_relevance_requires_same_source_and_page(self):
        self.assertEqual(self.flags, [False, True, False, True, True])

    def test_empty_payload_is_not_relevant(self):
        self.assertEqual(metrics.relevance_flags([{}, None], S, [1]), [False, False])

    def test_hit_at_k(self):
        self.assertEqual(metrics.hit_at_k(self.flags, 1), 0.0)
        self.assertEqual(metrics.hit_at_k(self.flags, 2), 1.0)

    def test_precision_at_k_uses_k_as_denominator(self):
        self.assertAlmostEqual(metrics.precision_at_k(self.flags, 4), 2 / 4)
        # 결과가 k보다 적게 와도 분모는 k
        self.assertAlmostEqual(metrics.precision_at_k([True], 3), 1 / 3)
        with self.assertRaises(ValueError):
            metrics.precision_at_k(self.flags, 0)

    def test_ranked_context_precision(self):
        # 관련 순위 2, 4: (1/2 + 2/4) / 2
        self.assertAlmostEqual(metrics.ranked_context_precision(self.flags, 4), 0.5)
        self.assertEqual(metrics.ranked_context_precision([True, True, False], 3), 1.0)
        self.assertEqual(metrics.ranked_context_precision([False, False], 2), 0.0)


class SummaryTest(unittest.TestCase):
    def test_percentile_matches_linear_interpolation(self):
        values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        self.assertAlmostEqual(metrics.percentile(values, 50), 5.5)
        self.assertAlmostEqual(metrics.percentile(values, 95), 9.55)
        self.assertEqual(metrics.percentile([7], 95), 7)
        with self.assertRaises(ValueError):
            metrics.percentile([], 50)

    def test_summarize_skips_none(self):
        s = metrics.summarize([1.0, None, 3.0])
        self.assertEqual(s["n"], 2)
        self.assertEqual(s["mean"], 2.0)
        self.assertEqual(metrics.summarize([None])["mean"], None)


if __name__ == "__main__":
    unittest.main()
