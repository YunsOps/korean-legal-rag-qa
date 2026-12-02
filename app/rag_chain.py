"""서비스는 두 체인을 연결하고, 평가는 같은 검색 입력을 모델별로 재사용함."""

from operator import itemgetter

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableParallel, chain

from app.retrieval import LegalRetriever

_retriever = LegalRetriever()
# 모델을 교체해도 질문과 지문이 같은 형식으로 전달되도록 프롬프트를 공유함.
_prompt = ChatPromptTemplate.from_messages([
    ("system", "제공된 지문에 근거해 한국어로 답하세요. 필요한 근거가 부족하면 그 점을 밝히세요."),
    ("human", "근거 지문\n{context}\n\n질문\n{question}"),
])


@chain
def context_chain(question: str) -> dict:
    """질문당 한 번 검색하고 다른 모델에도 전달할 입력을 구성함."""
    documents = _retriever.invoke(question)
    # 검색된 청크 전체를 같은 순서로 사용해 모델 입력과 표시할 출처를 일치시킴.
    sources = [{**doc.metadata, "text": doc.page_content} for doc in documents]
    context = "\n\n".join(
        f"[{source['source']} · {source['page']}쪽]\n{source['text']}"
        for source in sources
    )
    return {"question": question, "context": context, "sources": sources}


def build_answer_chain(model: BaseChatModel) -> Runnable[dict, dict]:
    """준비된 입력에서 모델 답변을 생성하고 출처는 입력의 메타데이터에서 전달함."""
    return RunnableParallel(
        answer=_prompt | model | StrOutputParser(),
        sources=itemgetter("sources"),
    )
