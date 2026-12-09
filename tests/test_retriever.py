"""실제 HTTP 요청 없이 LangChain 검색기의 검색 수 전달·원문 보존 확인."""

import unittest
from unittest.mock import patch

import httpx

from app.rag_chain import context_chain
from app.retrieval import LegalRetriever


class RetrieverTest(unittest.TestCase):
    def test_service_chain_requests_and_keeps_seven_chunks(self):
        """공통 체인의 7개 요청 및 일곱 번째 근거까지 순서대로 전달 확인."""
        chunks = [
            {"text": f"근거 {i}", "source": "법.pdf", "page": i, "chunk_index": 0}
            for i in range(1, 8)
        ]
        response = httpx.Response(200, json=chunks, request=httpx.Request("POST", "http://search.invalid/search"))
        retriever = LegalRetriever(search_url="http://search.invalid/search")
        with patch("app.rag_chain._retriever", retriever), patch("app.retrieval.httpx.post", return_value=response) as post:
            prepared = context_chain.invoke("신고 기한은?")
        post.assert_called_once_with(
            "http://search.invalid/search", json={"question": "신고 기한은?", "limit": 7}, timeout=120.0
        )
        self.assertEqual([s["text"] for s in prepared["sources"]], [f"근거 {i}" for i in range(1, 8)])
        self.assertEqual(prepared["context"], "\n\n".join(f"[법.pdf · {i}쪽]\n근거 {i}" for i in range(1, 8)))

    def test_http_failure_is_not_treated_as_empty_evidence(self):
        """검색 서버 오류의 빈 검색 결과 오인 방지 확인."""
        response = httpx.Response(500, request=httpx.Request("POST", "http://search.invalid/search"))
        with patch("app.retrieval.httpx.post", return_value=response), self.assertRaises(httpx.HTTPStatusError):
            LegalRetriever(search_url="http://search.invalid/search").invoke("신고 기한은?")


if __name__ == "__main__":
    unittest.main()
