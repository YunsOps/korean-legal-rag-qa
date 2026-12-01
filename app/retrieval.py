import httpx
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


class LegalRetriever(BaseRetriever):
    search_url: str

    def _get_relevant_documents(self, query: str) -> list[Document]:
        """노트북 검색 API의 결과를 LangChain 문서로 변환"""
        response = httpx.post(
            self.search_url,
            json={"question": query},
            timeout=30.0,
        )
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