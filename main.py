import os
from contextlib import asynccontextmanager

import gradio as gr
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.rag_chain import build_answer_chain, context_chain
from app.tracing import flush_traces, trace_config
from app.ui import build_ui

load_dotenv()

# .env에 지정된 Hugging Face Endpoint와 모델 연결
model = ChatOpenAI(
    model=os.environ["SERVICE_MODEL"],
    base_url=os.environ["HF_ENDPOINT_URL"].rstrip("/") + "/v1",
    api_key=os.environ["HF_TOKEN"],
    temperature=0,
    max_tokens=256,
    max_retries=0,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)

# API와 화면에서 공유하는 검색·답변 생성 체인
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
    """질문 한 건에 대한 RAG 실행 및 Langfuse 추적"""
    return rag.invoke(question.strip(), config=trace_config("legal-rag"))


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    return answer_question(request.question)


# 같은 질문 처리 함수를 사용하는 Gradio 화면을 /ui에 연결
app = gr.mount_gradio_app(app, build_ui(answer_question), path="/ui")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)