import os
from contextlib import asynccontextmanager
from pathlib import Path

import streamlit as st
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.rag_chain import build_answer_chain, context_chain
from app.tracing import flush_traces, trace_config

load_dotenv()

# .env에 지정된 Hugging Face Endpoint와 모델 연결
model = ChatOpenAI(
    model=os.environ["SERVICE_MODEL"],
    base_url=os.environ["HF_ENDPOINT_URL"].rstrip("/") + "/v1",
    api_key=os.environ["HF_TOKEN"],
    temperature=0,
    max_tokens=256,
    max_retries=0,
    # Qwen 채팅 템플릿에 전달할 사고 모드 비활성화 옵션
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)

# 서비스 시작 시 한 번 구성해 모든 질문에서 재사용할 검색·답변 체인
rag = context_chain | build_answer_chain(model)


@asynccontextmanager
async def lifespan(_app: st.App):
    try:
        yield
    finally:
        # 서버 종료 시 남은 Langfuse 기록 전송
        flush_traces()


# 실행 폴더에 관계없이 main.py를 기준으로 Streamlit 화면 경로 결정
ui = st.App(Path(__file__).resolve().parent / "app" / "ui.py", lifespan=lifespan)
# FastAPI 서버와 함께 Streamlit 런타임을 시작하고 종료하도록 연결
app = FastAPI(title="한국어 법률 RAG", lifespan=ui.lifespan())


class AskRequest(BaseModel):
    # 공백 이외의 문자가 하나 이상인 질문만 허용
    question: str = Field(pattern=r"\S")


def answer_question(question: str) -> dict:
    """검색과 모델 호출을 하나의 Langfuse 트레이스로 기록하고 답변·근거 반환"""
    return rag.invoke(question.strip(), config=trace_config("legal-rag"))


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    return answer_question(request.question)


@app.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    """서버 기본 주소에서 질의응답 화면으로 이동"""
    return RedirectResponse("/ui/")


app.mount("/ui", ui)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
