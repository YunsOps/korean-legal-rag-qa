import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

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


class EndpointChatOpenAI(ChatOpenAI):
    """HF 서버가 마지막 스트림 조각에 추가한 메모리 측정값 보존"""

    def _convert_chunk_to_generation_chunk(self, chunk, default_chunk_class, base_generation_info):
        # 기본 변환에서 제외되는 metrics만 메타데이터에 추가하고 기존 본문·토큰 처리 유지
        result = super()._convert_chunk_to_generation_chunk(chunk, default_chunk_class, base_generation_info)
        if result is not None and isinstance(chunk.get("metrics"), dict):
            result.message.response_metadata["metrics"] = chunk["metrics"]
        return result


# .env에 지정된 Hugging Face Endpoint와 모델 연결
model = EndpointChatOpenAI(
    model=os.environ["SERVICE_MODEL"],
    base_url=os.environ["HF_ENDPOINT_URL"].rstrip("/") + "/v1",
    api_key=os.environ["HF_TOKEN"],
    temperature=0,
    max_tokens=1024,
    max_retries=0,
    # 스트리밍 응답의 마지막 조각에 토큰 사용량 포함 요청
    stream_usage=True,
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


@app.post("/ask/stream")
async def ask_stream(request: AskRequest) -> AsyncIterator[dict]:
    """같은 RAG 체인의 검색 완료·답변 조각·최종 결과를 JSON Lines로 전송"""
    retrieval_name = context_chain.get_name()
    started_at = perf_counter()
    try:
        config = trace_config("legal-rag")
        final_step = None
        token_usage = {}
        metrics = {}
        async for event in rag.astream_events(
            request.question.strip(),
            config=config,
            version="v2",
            include_names=[retrieval_name, model.get_name(), config["run_name"]],
        ):
            if event["event"] == "on_chat_model_stream":
                # 빈 조각을 제외한 답변 본문을 수신 즉시 화면으로 전달
                text = event["data"]["chunk"].content
                if isinstance(text, str) and text:
                    yield {"stage": "token", "text": text}
            if event["event"] == "on_chat_model_end":
                # 문자열 변환 전에 모델 응답에서 실제로 제공된 토큰 수만 보관
                message = event["data"]["output"]
                # 두 메모리 지표를 합산하지 않고 서버가 제공한 MiB 값 그대로 전달
                metrics = {
                    key: value
                    for key, value in (message.response_metadata.get("metrics") or {}).items()
                    if key in ("gpu_memory_peak_mib", "torch_extra_peak_mib")
                    and isinstance(value, (int, float))
                }
                usage = message.response_metadata.get("token_usage") or {}
                # 스트리밍 응답의 LangChain 표준 사용량을 기존 화면 필드에 대응
                if message.usage_metadata:
                    usage = {
                        "prompt_tokens": message.usage_metadata.get("input_tokens"),
                        "completion_tokens": message.usage_metadata.get("output_tokens"),
                        "total_tokens": message.usage_metadata.get("total_tokens"),
                    }
                token_usage = {
                    key: usage[key]
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                    if usage.get(key) is not None
                }
            if event["name"] == retrieval_name and event["event"] == "on_chain_start":
                started_at = perf_counter()
            if event["event"] != "on_chain_end":
                continue
            now = perf_counter()
            seconds = now - started_at
            if event["name"] == retrieval_name:
                # 모델에 전달할 지문이 준비된 시점을 두 단계의 경계로 사용
                started_at = now
                yield {"stage": "retrieval", "seconds": seconds}
            elif not event["parent_ids"]:
                final_step = {"stage": "generation", "seconds": seconds, "result": event["data"]["output"]}
        # 체인의 종료 콜백까지 처리한 뒤 UI에 최종 응답 전달
        if final_step is None:
            raise RuntimeError("RAG 체인의 최종 응답 누락")
        yield {**final_step, "token_usage": token_usage, "metrics": metrics}
    except Exception:
        # 스트림 시작 후에는 HTTP 상태 코드 대신 오류 이벤트로 실패 전달
        logging.getLogger(__name__).exception("법률 질의응답 처리 실패")
        yield {"stage": "error", "seconds": perf_counter() - started_at}


@app.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    """서버 기본 주소에서 질의응답 화면으로 이동"""
    return RedirectResponse("/ui/")


app.mount("/ui", ui)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)
