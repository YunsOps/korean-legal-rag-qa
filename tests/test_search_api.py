"""실제 모델 로딩·서버 접속 없이 검색 API의 입출력과 요청 구성 검증."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from qdrant_client import models

from app.lexical import bm25_text

# 모듈 초기화 시 외부 자원 생성을 대체하여 모델 다운로드·Qdrant 접속 방지
with (
    patch("sentence_transformers.SentenceTransformer"),
    patch("sentence_transformers.CrossEncoder"),
    patch("qdrant_client.QdrantClient"),
    patch("dotenv.load_dotenv"),
    patch.dict(os.environ, {"QDRANT_URL": "http://unused.invalid", "QDRANT_API_KEY": ""}),
):
    from app import reranker, search_api


class SearchApiTest(unittest.TestCase):
    def setUp(self):
        self.encoder = Mock()
        self.encoder.encode.return_value.tolist.return_value = [0.1] * 1024
        self.qdrant = Mock()
        self.qdrant.query_points.return_value = SimpleNamespace(points=[])
        self.rerank_model = Mock()
        self.rerank_model.predict.side_effect = lambda pairs, **kwargs: list(range(len(pairs)))
        rerank_patch = patch.object(reranker, "_model", self.rerank_model)
        rerank_patch.start()
        self.addCleanup(rerank_patch.stop)
        self.encoder_patch = patch.object(search_api, "encoder", self.encoder)
        self.qdrant_patch = patch.object(search_api, "qdrant", self.qdrant)
        self.encoder_patch.start()
        self.qdrant_patch.start()
        self.addCleanup(self.encoder_patch.stop)
        self.addCleanup(self.qdrant_patch.stop)
        self.client = TestClient(search_api.app)
        self.addCleanup(self.client.close)

    def test_hybrid_request_and_original_text_response(self):
        """질문별 검색 방식 분리 및 재정렬 순서·원문·출처 보존 확인."""
        payloads = [
            {"text": "제18조 원문", "source": "법령.pdf", "page": 9, "chunk_index": 1, "bm25_text": "검색 전용"},
            {"text": "관련 조항 원문", "source": "법령.pdf", "page": 10, "chunk_index": 0},
        ]
        self.qdrant.query_points.return_value = SimpleNamespace(
            points=[SimpleNamespace(payload=p) for p in payloads]
        )
        question = "해운법 시행령 제18조에 따른 지원"
        response = self.client.post("/search", json={"question": f" {question} "})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [
            {k: v for k, v in p.items() if k != "bm25_text"} for p in reversed(payloads)
        ])
        self.encoder.encode.assert_called_once_with(question, prompt_name="query", normalize_embeddings=True)
        self.qdrant.query_points.assert_called_once()
        request = self.qdrant.query_points.call_args.kwargs
        self.assertEqual(request["collection_name"], "korean_legal_chunks_hybrid_384")
        self.assertEqual(request["limit"], 20)
        dense, lexical = request["prefetch"]
        self.assertEqual((dense.limit, lexical.limit), (20, 20))
        self.assertEqual(dense.query, [0.1] * 1024)
        self.assertEqual(lexical.using, "bm25_text")
        self.assertEqual(lexical.query.text, bm25_text(question))
        self.assertEqual(request["query"].fusion, models.Fusion.RRF)
        pairs = self.rerank_model.predict.call_args.args[0]
        self.assertEqual(pairs[0], (question, "[법령.pdf · 9쪽]\n제18조 원문"))

    def test_reranks_all_twenty_candidates_before_selecting_final_results(self):
        """RRF 하위 후보의 승격 및 기본 7개·명시적 3개 반환 확인."""
        payloads = [
            {"text": f"청크 {i}", "source": "법령.pdf", "page": i + 1, "chunk_index": i}
            for i in range(20)
        ]
        self.qdrant.query_points.return_value = SimpleNamespace(
            points=[SimpleNamespace(payload=p) for p in payloads]
        )
        for body, limit in (({"question": "허가"}, 7), ({"question": "허가", "limit": 3}, 3)):
            with self.subTest(limit=limit):
                response = self.client.post("/search", json=body)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), list(reversed(payloads))[:limit])
                self.assertEqual(len(self.rerank_model.predict.call_args.args[0]), 20)
                self.assertEqual(self.qdrant.query_points.call_args.kwargs["limit"], 20)

    def test_no_keywords_uses_only_vector_candidates(self):
        """검색어가 없는 입력에서 빈 BM25 질의 제외 확인."""
        response = self.client.post("/search", json={"question": "!!!"})
        self.assertEqual(response.status_code, 200)
        request = self.qdrant.query_points.call_args.kwargs
        self.assertEqual(len(request["prefetch"]), 1)

    def test_explicit_final_limit_and_empty_results(self):
        """최종 개수 변경 시 후보 수 유지 및 실제 빈 결과 전달 확인."""
        response = self.client.post("/search", json={"question": "허가신청", "limit": 3})
        self.assertEqual(response.json(), [])
        request = self.qdrant.query_points.call_args.kwargs
        self.assertEqual(request["limit"], 20)
        self.assertEqual([p.limit for p in request["prefetch"]], [20, 20])
        self.rerank_model.predict.assert_not_called()

    def test_invalid_requests_do_not_call_models_or_database(self):
        """빈 질문·허용 범위 밖 개수의 검색 실행 전 거부 확인."""
        for body in ({"question": "  "}, {"question": "허가", "limit": 0}, {"question": "허가", "limit": 11}):
            with self.subTest(body=body):
                self.assertEqual(self.client.post("/search", json=body).status_code, 422)
        self.encoder.encode.assert_not_called()
        self.qdrant.query_points.assert_not_called()
        self.rerank_model.predict.assert_not_called()


if __name__ == "__main__":
    unittest.main()
