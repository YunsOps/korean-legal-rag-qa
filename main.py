import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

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

question = "지문: 자료실은 오후 6시에 닫습니다.\n질문: 자료실은 몇 시에 닫나요?"

try:
    response = model.invoke(question, config=trace_config("base-model-check"))
    print(response.content)
finally:
    flush_traces()