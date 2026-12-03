"""LLM-as-a-Judge: 정확성·누락·④ Context Recall·⑤ Faithfulness·⑥ Answer Relevance (로컬에서 채점)

- 판정 모델: JUDGE_MODEL (+ JUDGE_BASE_URL, JUDGE_API_KEY). 없으면 서비스 엔드포인트의 SERVICE_MODEL
- JUDGE_MODEL은 기본으로 추론을 끄고(none) temperature 0으로 채점 (같은 답엔 같은 점수)
- JUDGE_REASONING_EFFORT=low 등으로 추론을 켜면 temperature는 보내지 않음 (gpt-6-luna 같은 추론 모델은 추론 중엔 0을 거부)
- 지표마다 필요한 자료(질문·생성 답변·검색 근거·기준 답안)만 넣어 한 번씩 묻고, 점수(0~1)와 채점 이유를 받음
"""

import json
import os
from functools import cache

from langchain_openai import ChatOpenAI
from langfuse import Evaluation

from app.tracing import trace_config

SYSTEM = (
    "당신은 한국어 법률 문서 질의응답을 채점하는 평가자입니다. "
    "주어진 자료만 근거로 판단하고, 자료에 없는 내용을 배경지식으로 채우지 않습니다. "
    "법령명·조항·기한·금액·대상·조건·예외가 하나라도 다르면 다른 내용으로 봅니다."
)
CLAIMS = (
    "사실 하나씩 담은 짧은 주장으로 나눕니다. 조건·기한·금액·대상·예외는 각각 따로 나눕니다. "
    "인사말, 출처 표기, \"근거가 부족합니다\" 같은 답변 거부 문장은 주장에서 뺍니다."
)
OUTPUT = '다른 설명 없이 JSON 하나만 출력합니다: {"reason": "채점 이유", "score": 0~1 사이 숫자}'
LABELS = {
    "question": "질문",
    "expected_answer": "정답",
    "reference_context": "정답 근거 원문",
    "context": "검색된 근거 지문",
    "answer": "모델 답변",
    "paraphrases": "같은 뜻을 다르게 표현한 질문과 그 답변",
}

# 지표 이름: (넣을 자료, 채점 방법)
CRITERIA = {
    "answer_correctness": (
        ("question", "expected_answer", "reference_context", "answer"),
        f"1. 모델 답변을 {CLAIMS}\n"
        "2. 각 주장을 정답과 정답 근거 원문에 비추어 일치 / 불일치(법령명·조항·숫자·기한·대상·조건·결론이 다름) / "
        "확인 불가로 판정합니다.\n"
        "3. score = 일치 주장 수 ÷ 전체 주장 수. 주장이 없으면(답변 거부 등) 0입니다.\n"
        "reason에는 주장마다 [일치/불일치/확인 불가]를 한 줄씩 적고, 불일치는 무엇이 다른지 적습니다.",
    ),
    "answer_completeness": (
        ("question", "expected_answer", "reference_context", "answer"),
        "1. 정답을 질문에 답하는 데 꼭 필요한 요소(결론, 요건·조건, 기한, 금액·수치, 대상, 예외, 절차)로 나눕니다.\n"
        "2. 각 요소가 모델 답변에 같은 뜻으로 들어 있으면 포함, 없으면 누락입니다. "
        "정답 근거 원문은 요소의 뜻을 확인할 때만 씁니다.\n"
        "3. score = 포함된 요소 수 ÷ 전체 요소 수.\n"
        "reason에는 요소마다 [포함/누락]을 한 줄씩 적습니다.",
    ),
    "context_recall": (
        ("question", "expected_answer", "context"),
        f"1. 정답을 {CLAIMS}\n"
        "2. 각 주장이 검색된 근거 지문만으로 뒷받침되는지 판정합니다 (뒷받침 / 지문에 없음).\n"
        "3. score = 뒷받침되는 주장 수 ÷ 전체 주장 수.\n"
        "reason에는 주장마다 [뒷받침/지문에 없음]을 한 줄씩 적습니다.",
    ),
    "faithfulness": (
        ("question", "context", "answer"),
        f"1. 모델 답변을 {CLAIMS}\n"
        "2. 각 주장을 검색된 근거 지문만으로 뒷받침 / 모순(내재적 환각: 숫자·기한·대상·조건이 어긋남) / "
        "근거 없음(외재적 환각: 지문에서 확인할 수 없음)으로 판정합니다.\n"
        "3. score = 뒷받침 주장 수 ÷ 전체 주장 수. 주장이 없으면 1이고 reason에 '주장 없음'을 적습니다.\n"
        "reason에는 주장마다 [뒷받침/모순/근거 없음]을 한 줄씩 적습니다.",
    ),
    "answer_relevance": (
        ("question", "answer"),
        "답변이 질문에 맞게 답했는지만 봅니다 (사실 여부는 보지 않음). 0~4점으로 판정하고 score는 점수 ÷ 4입니다.\n"
        "4점: 묻는 모든 부분에 직접 답하고 군더더기가 없음 / 3점: 대부분 답했지만 작은 부분이 빠졌거나 조금 장황함 / "
        "2점: 일부만 답했거나 상당 부분이 질문과 벗어남 / 1점: 질문과 거의 관련 없음 / "
        "0점: 무관하거나 답하지 않음 (근거 부족을 이유로 답하지 않은 경우 포함)\n"
        "reason에는 몇 점인지와 이유를 한두 문장으로 적습니다.",
    ),
}


@cache
def judge_model() -> ChatOpenAI:
    """채점 LLM (모든 모델의 실험에 같은 판정 모델·설정)"""
    if os.environ.get("JUDGE_MODEL"):
        # 빈 값이면 None: 주소는 OpenAI API, 키는 OPENAI_API_KEY로 넘어감
        # 기본은 추론을 끔(none): 추론 토큰 없이 답하고 temperature 0을 받음. JUDGE_REASONING_EFFORT=low 등으로 켜면 temperature는 보내지 않음
        effort = os.environ.get("JUDGE_REASONING_EFFORT") or "none"
        return ChatOpenAI(model=os.environ["JUDGE_MODEL"], base_url=os.environ.get("JUDGE_BASE_URL") or None,
                          api_key=os.environ.get("JUDGE_API_KEY") or None, reasoning_effort=effort,
                          temperature=0 if effort == "none" else None, max_tokens=1024, max_retries=2)
    return ChatOpenAI(
        model=os.environ["SERVICE_MODEL"],
        base_url=os.environ["HF_ENDPOINT_URL"].rstrip("/") + "/v1",
        api_key=os.environ["HF_TOKEN"],
        temperature=0,
        max_tokens=1024,
        max_retries=2,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


def model_name() -> str:
    """실험 설명·metadata에 남길 판정 모델 (추론 설정을 바꿨으면 함께 적어 실험끼리 구분)"""
    model = judge_model()
    return f"{model.model_name} (reasoning {model.reasoning_effort})" if model.reasoning_effort else model.model_name


def messages(case: dict, fields: tuple[str, ...], rubric: str) -> list[tuple[str, str]]:
    """판정 요청: 지표에 필요한 자료만 넣고 채점 방법과 출력 형식을 붙임"""
    material = "\n\n".join(f"{LABELS[f]}\n{case[f]}" for f in fields)
    return [("system", SYSTEM), ("human", f"{material}\n\n채점 방법\n{rubric}\n\n{OUTPUT}")]


def parse(text: str) -> tuple[float, str]:
    """판정 응답 속 JSON → (0~1로 자른 점수, 채점 이유)"""
    data = json.loads(text[text.index("{"): text.rindex("}") + 1])
    return min(max(float(data["score"]), 0.0), 1.0), str(data.get("reason", "")).strip()


def run(requests: dict[str, list]) -> list[Evaluation]:
    """판정 요청을 한 번에 보내 지표별 Evaluation으로 (실패한 판정은 알리고 빼서 나머지 점수는 남김)"""
    names = list(requests)
    replies = judge_model().batch(
        [requests[name] for name in names],
        config=[trace_config(f"judge:{name}") for name in names],
        return_exceptions=True,
    )
    evaluations = []
    for name, reply in zip(names, replies):
        try:
            if isinstance(reply, Exception):
                raise reply
            score, reason = parse(reply.content)
        except Exception as error:
            print(f"  [판정 실패] {name}: {type(error).__name__}: {error}")
            continue
        evaluations.append(Evaluation(name=name, value=score, comment=reason))
    return evaluations


def evaluate(case: dict) -> list[Evaluation]:
    """평가 함수: 생성 답변·검색 근거·기준 답안으로 판정 지표 5개 채점"""
    return run({name: messages(case, fields, rubric) for name, (fields, rubric) in CRITERIA.items()})
