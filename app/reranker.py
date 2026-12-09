"""질문과 검색 청크의 관련성을 평가하여 원문·출처를 함께 재정렬."""

import torch
from sentence_transformers import CrossEncoder

from app.rag_config import RERANK_MODEL

# 검색 서버에서 한 번 로딩하여 재사용, CPU 추론용 float32 지정
# 순위 계산에 원점수를 사용하여 확률 변환에 따른 점수 포화 방지
_model = CrossEncoder(
    RERANK_MODEL,
    device="cpu",
    model_kwargs={"dtype": torch.float32},
    activation_fn=torch.nn.Identity(),
)


def rerank(question: str, chunks: list[dict], limit: int) -> list[dict]:
    """검색 후보의 관련성 내림차순 정렬 및 요청 개수 반환."""
    if not chunks:
        return []

    # BM25 전처리 문자열 대신 질문 원문과 출처를 포함한 청크 원문 사용
    pairs = [
        (question, f"[{chunk['source']} · {chunk['page']}쪽]\n{chunk['text']}")
        for chunk in chunks
    ]
    # CPU 메모리 사용을 고려한 소규모 배치 처리
    scores = _model.predict(pairs, batch_size=4, show_progress_bar=False)
    # 동점일 때 기존 RRF 순서 유지, 청크 본문과 출처의 대응 관계 보존
    ranked = sorted(zip(scores, chunks, strict=True), key=lambda pair: float(pair[0]), reverse=True)
    return [chunk for _, chunk in ranked[:limit]]
