"""시험용 가짜 검색기·채팅 모델 (네트워크 없이 app/rag_chain.py의 실제 체인을 돌리기 위함)"""

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

GOLD_SOURCE = "법.pdf"


def documents() -> list[Document]:
    """검색 API 응답을 LegalRetriever가 바꾼 형태(기본 7개, 모두 모델 입력): 2위가 정답 쪽(3쪽)"""
    return [
        Document(page_content="제1조 목적", metadata={"source": GOLD_SOURCE, "page": 1, "chunk_index": 0}),
        Document(page_content="신고는 30일 이내에 하여야 한다.", metadata={"source": GOLD_SOURCE, "page": 3, "chunk_index": 0}),
        Document(page_content="다른 법 내용", metadata={"source": "다른.pdf", "page": 3, "chunk_index": 1}),
        Document(page_content="부칙", metadata={"source": GOLD_SOURCE, "page": 9, "chunk_index": 0}),
        Document(page_content="신고서 서식", metadata={"source": GOLD_SOURCE, "page": 3, "chunk_index": 1}),
        Document(page_content="추가 신고 조건", metadata={"source": GOLD_SOURCE, "page": 4, "chunk_index": 0}),
        Document(page_content="신고 예외 사유", metadata={"source": GOLD_SOURCE, "page": 5, "chunk_index": 0}),
    ]


class FakeRetriever(BaseRetriever):
    """질문과 상관없이 정해진 문서 중 앞의 returned개를 돌려주고, 받은 질문을 기록"""

    queries: list = Field(default_factory=list)
    returned: int = 7  # 검색 API가 돌려주는 개수 (재배포 전 API 흉내는 3 또는 5)

    def _get_relevant_documents(self, query, *, run_manager=None):
        self.queries.append(query)
        return documents()[: self.returned]


class FakeChat(BaseChatModel):
    """단어 단위로 스트리밍하고 마지막 조각에 토큰 사용량을 싣는 OpenAI 호환 모델 흉내"""

    reply: str = "30일 이내에 신고해야 합니다."
    usage: dict | None = Field(default_factory=lambda: {"input_tokens": 120, "output_tokens": 9, "total_tokens": 129})
    seen: list = Field(default_factory=list)
    metrics: dict | None = None  # 서빙 서버가 마지막 조각에 싣는 VRAM 지표 흉내 (None이면 보내지 않음)

    @property
    def _llm_type(self) -> str:
        return "fake-chat"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        message = AIMessage(content=self.reply, usage_metadata=self.usage)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        words = self.reply.split(" ")
        for i, word in enumerate(words):
            text = word if i == len(words) - 1 else word + " "
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=text))
            if run_manager:
                run_manager.on_llm_new_token(text, chunk=chunk)
            yield chunk
        if self.usage or self.metrics:
            meta = {"metrics": dict(self.metrics)} if self.metrics else {}
            yield ChatGenerationChunk(message=AIMessageChunk(content="", usage_metadata=self.usage, response_metadata=meta))


def no_tracing(name: str) -> dict:
    """app.tracing.trace_config 대신 쓰는 설정 (Langfuse 접속 없이 실행 이름만)"""
    return {"run_name": name, "callbacks": []}
