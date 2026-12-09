"""모델 다운로드 없이 재정렬 결과와 원문·출처 대응 관계 검증."""

import unittest
from unittest.mock import Mock, patch

with patch("sentence_transformers.CrossEncoder"):
    from app import reranker


class RerankerTest(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        model_patch = patch.object(reranker, "_model", self.model)
        model_patch.start()
        self.addCleanup(model_patch.stop)
        self.chunks = [
            {"text": f"원문 {i}", "source": f"법령{i}.pdf", "page": i + 1, "chunk_index": i}
            for i in range(3)
        ]

    def test_ranking_keeps_original_chunks_and_source_information(self):
        """원점수 순위 적용 및 본문·출처 보존, 원본 목록의 변경 방지 확인."""
        self.model.predict.return_value = [-2.0, 4.0, 1.0]
        original = [dict(chunk) for chunk in self.chunks]
        result = reranker.rerank("제18조 질문", self.chunks, 2)
        self.assertEqual(result, [self.chunks[1], self.chunks[2]])
        self.assertEqual(self.chunks, original)
        self.model.predict.assert_called_once_with(
            [("제18조 질문", f"[법령{i}.pdf · {i + 1}쪽]\n원문 {i}") for i in range(3)],
            batch_size=4, show_progress_bar=False,
        )

    def test_ties_keep_rrf_order_and_short_results_are_not_padded(self):
        """동점 후보의 RRF 순서 유지 및 부족한 결과의 중복 채우기 방지 확인."""
        self.model.predict.return_value = [1.0, 1.0, -1.0]
        self.assertEqual(reranker.rerank("질문", self.chunks, 7), self.chunks)

    def test_empty_candidates_skip_inference(self):
        """검색 결과가 없을 때 재정렬 모델 호출 생략 확인."""
        self.assertEqual(reranker.rerank("질문", [], 7), [])
        self.model.predict.assert_not_called()

    def test_model_failure_is_not_silently_replaced_with_rrf_results(self):
        """재정렬 실패 시 실험 조건을 바꾼 결과의 조용한 반환 방지 확인."""
        self.model.predict.side_effect = RuntimeError("reranker unavailable")
        with self.assertRaisesRegex(RuntimeError, "reranker unavailable"):
            reranker.rerank("질문", self.chunks, 7)


if __name__ == "__main__":
    unittest.main()
