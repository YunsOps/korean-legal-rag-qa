import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from app.retrieval import LegalRetriever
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
retriever = LegalRetriever(search_url=os.environ["RAG_SEARCH_URL"])

try:
    docs = retriever.invoke(question, config=trace_config("retrieval-check"))

    for rank, doc in enumerate(docs, start=1):
        print(f"\n[{rank}] {doc.metadata['source']} · {doc.metadata['page']}쪽")
        print(" ".join(doc.page_content.split())[:160])
finally:
    flush_traces()