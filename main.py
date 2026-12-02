import os

import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI

from pydantic import BaseModel, Field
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

# 서버 프로세스에서 공유하는 검색·답변 생성 체인
rag = context_chain | build_answer_chain(model)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        yield
    finally:
        # 서버 종료 시 남은 Langfuse 기록 전송
        flush_traces()


app = FastAPI(title="한국어 법률 RAG", lifespan=lifespan)


class AskRequest(BaseModel):
    # 공백 이외의 문자가 하나 이상인 질문만 허용
    question: str = Field(pattern=r"\S")


def answer_question(question: str) -> dict:
    """API와 Gradio에서 함께 사용할 질문 한 건의 RAG 실행"""
    return rag.invoke(question.strip(), config=trace_config("legal-rag"))


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    return answer_question(request.question)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
