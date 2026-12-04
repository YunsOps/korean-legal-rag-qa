"""⑦ robustness(강건성): 같은 뜻의 패러프레이즈 질문 3개에도 결론이 같은지 LLM 판정 (강건성 Dataset final-noised·dev-noised 실행에만)"""

from langfuse import Evaluation

from evaluation import judge

THRESHOLD = 0.9  # 설계안의 출시 기준: 결론 일치율 90% 이상

RUBRIC = (
    "1. 목록의 답변마다 핵심 결론(가능 여부, 기한, 금액, 대상, 필요 조건)이 위의 모델 답변과 같은지 판정합니다.\n"
    "2. 표현·순서·길이가 달라도 핵심 결론이 같으면 같음입니다. "
    "한쪽만 답하지 않았거나 필요한 조건이 빠져 결론이 달라지면 다름입니다.\n"
    "3. 모두 같으면 score 1, 하나라도 다르면 0입니다.\n"
    "reason에는 답변마다 [같음/다름]과, 다르면 어느 결론이 다른지 한 줄씩 적습니다."
)


def evaluate(case: dict) -> list[Evaluation]:
    """평가 함수: 원 질문 답변과 패러프레이즈 답변들의 결론 일치 (1/0, 패러프레이즈가 없으면 건너뜀)"""
    paraphrases = case.get("paraphrases")
    if not paraphrases:
        return []
    listed = "\n\n".join(f"질문 {i}: {p['question']}\n답변 {i}: {p['answer']}" for i, p in enumerate(paraphrases, 1))
    request = judge.messages({**case, "paraphrases": listed}, ("question", "answer", "paraphrases"), RUBRIC)
    return [Evaluation(name=e.name, value=float(e.value >= 1), comment=e.comment)
            for e in judge.run({"robustness": request})]


def summarize_run(*, item_results, **kwargs) -> list[Evaluation]:
    """실험 평가: 결론 일치율과 출시 기준(90%) 통과 여부"""
    scores = [e.value for r in item_results for e in r.evaluations if e.name == "robustness"]
    if not scores:
        return []
    rate = sum(scores) / len(scores)
    verdict = "통과" if rate >= THRESHOLD else "미달"
    return [Evaluation(name="robustness_rate", value=rate,
                       comment=f"{len(scores)}문항 · 출시 기준 {THRESHOLD:.0%} {verdict}")]
