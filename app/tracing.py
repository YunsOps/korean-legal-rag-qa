from langfuse import get_client
from langfuse.langchain import CallbackHandler


def trace_config(name: str):
    """LangChain 호출에 전달할 추적 이름과 콜백 구성"""
    return {"run_name": name, "callbacks": [CallbackHandler()]}


def flush_traces():
    """스크립트 종료 전 남은 추적 기록 전송"""
    get_client().flush()