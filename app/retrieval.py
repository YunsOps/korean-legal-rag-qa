"""노트북 검색 API를 LangChain 검색기로 연결함."""

import os
from pathlib import Path

import httpx
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from app.rag_config import RETRIEVAL_K

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)


class LegalRetriever(BaseRetriever):
    """질문을 노트북에 보내고 검색 순서대로 본문과 출처 반환."""

    search_url: str | None = None
    # 서버 기본값에 의존하지 않는 서비스·평가 공통 검색 수 지정
    limit: int = Field(default=RETRIEVAL_K, ge=1, le=10)

    def _get_relevant_documents(self, query: str) -> list[Document]:
        # 저장한 지문으로 평가할 때도 모듈을 사용할 수 있도록 검색 시점에 주소를 읽음.
        url = self.search_url if self.search_url is not None else os.environ["RAG_SEARCH_URL"]
        # CPU 재정렬 및 일시적인 서버 대기를 고려한 응답 대기 시간 120초 설정
        response = httpx.post(url, json={"question": query, "limit": self.limit}, timeout=120.0)
        # 검색 장애와 정상적인 빈 결과를 구분함.
        response.raise_for_status()

        return [
            Document(
                page_content=chunk["text"],
                metadata={
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "chunk_index": chunk["chunk_index"],
                },
            )
            for chunk in response.json()
        ]
