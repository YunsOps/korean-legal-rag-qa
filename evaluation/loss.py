"""① Validation Loss: 답변 토큰에만 계산한 Cross-Entropy (질문·지문 토큰은 제외)

Colab 학습 노트북에서 체크포인트마다 불러 쓰는 용도. 예:
    from evaluation.loss import answer_only_loss, chat_prompt
    pairs = [(chat_prompt(tokenizer, r["question"], r["context"]), r["answer"] + "<|im_end|>") for r in dev_rows]
    print(answer_only_loss(model, tokenizer, pairs))
Loss는 학습 감시(Early Stopping)에만 쓰고, 체크포인트 선택은 생성 답변의 채점 결과로 함.
"""

import math
from collections.abc import Iterable

import torch
import torch.nn.functional as F

from evaluation.metrics import peak_vram_gib

# app/rag_chain.py의 서비스 프롬프트와 같은 문구 (바꿀 때 함께 수정)
SYSTEM_PROMPT = "제공된 지문에 근거해 한국어로 답하세요. 필요한 근거가 부족하면 그 점을 밝히세요."
HUMAN_TEMPLATE = "근거 지문\n{context}\n\n질문\n{question}"


def chat_prompt(tokenizer, question: str, context: str) -> str:
    """서비스와 같은 형식의 채팅 프롬프트 (assistant 차례 시작까지)"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": HUMAN_TEMPLATE.format(context=context, question=question)},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


@torch.no_grad()
def answer_only_loss(model, tokenizer, pairs: Iterable[tuple[str, str]]) -> dict:
    """(프롬프트, 답변) 쌍의 답변 토큰 평균 Cross-Entropy

    문항별 평균을 다시 평균하지 않고 전체 답변 토큰으로 가중 평균함
    (학습 때 답변 토큰만 Loss에 넣는 방식과 같은 기준).
    """
    model.eval()
    device = next(model.parameters()).device
    total_nll, total_tokens, n = 0.0, 0, 0

    for prompt, answer in pairs:
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
        if not answer_ids:
            continue
        input_ids = torch.tensor([prompt_ids + answer_ids], device=device)
        logits = model(input_ids=input_ids).logits[0]

        # 위치 t의 출력이 t+1번째 토큰을 예측하므로, 답변 토큰을 맞히는 위치만 잘라 냄
        start = len(prompt_ids)
        predicted = logits[start - 1 : -1] if start else logits[:-1]
        targets = input_ids[0, start:] if start else input_ids[0, 1:]
        total_nll += F.cross_entropy(predicted.float(), targets, reduction="sum").item()
        total_tokens += targets.numel()
        n += 1

    if not total_tokens:
        raise ValueError("답변 토큰이 없어 Loss를 계산할 수 없습니다.")
    loss = total_nll / total_tokens
    return {
        "loss": loss,
        "perplexity": math.exp(loss),
        "answer_tokens": total_tokens,
        "examples": n,
        "vram": peak_vram_gib(),
    }
