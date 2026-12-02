import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from app.rag_chain import build_answer_chain, context_chain
from app.tracing import trace_config, flush_traces

load_dotenv()

model = ChatOpenAI(
    model=os.environ["SERVICE_MODEL"],
    base_url=os.environ["HF_ENDPOINT_URL"].rstrip("/") + "/v1",
    api_key=os.environ["HF_TOKEN"],
    temperature=0,
    max_tokens=256,
    max_retries=0,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)

question = "광역노후준비지원센터 지정신청을 할 때 필요한 서류는 무엇인가요?"

# 질문 하나로 검색과 답변 생성을 실행하는 RAG 체인 구성
rag = context_chain | build_answer_chain(model)

try:
    result = rag.invoke(question, config=trace_config("legal-rag"))
    print(result["answer"])

    # 모델에 전달한 지문의 파일명과 쪽수 출력
    for rank, source in enumerate(result["sources"], start=1):
        print(f"[{rank}] {source['source']} · {source['page']}쪽")
finally:
    flush_traces()
