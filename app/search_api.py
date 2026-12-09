"""법률 청크의 하이브리드 검색과 색인된 원본 문서 목록 제공."""

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from app.lexical import bm25_text
from app.rag_config import CANDIDATE_LIMIT, COLLECTION, RERANK_CANDIDATE_LIMIT, RETRIEVAL_K
from app.reranker import rerank

# Qdrant 접속 설정을 읽어오기
load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)

app = FastAPI()

# 임베딩 모델 초기 로딩
encoder = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
qdrant = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ["QDRANT_API_KEY"],
)


class SearchRequest(BaseModel):
    """임베딩 전에 빈 문자열과 공백으로만 이루어진 질문을 걸러냄"""
    question: str = Field(pattern=r"\S")
    # 두 검색의 후보 결합 후 모델에 전달할 최종 청크 수 지정
    limit: int = Field(default=RETRIEVAL_K, ge=1, le=10)


class SearchChunk(BaseModel):
    """검색 후보의 원문과 PDF 내 위치를 정의"""
    text: str
    source: str
    page: int
    chunk_index: int


@app.get("/documents")
def indexed_documents() -> list[str]:
    """검색에 사용하는 컬렉션에서 중복을 제거한 원본 PDF 파일명 반환"""
    sources: set[str] = set()
    offset = None
    while True:
        # 본문과 벡터를 제외하고 파일명만 조회하며 마지막 페이지까지 순회
        points, offset = qdrant.scroll(
            collection_name=COLLECTION, offset=offset, limit=512,
            with_payload=["source"], with_vectors=False,
        )
        for point in points:
            source = (point.payload or {}).get("source")
            if isinstance(source, str) and source.strip():
                sources.add(source)
        if offset is None:
            return sorted(sources)


@app.post("/search", response_model=list[SearchChunk])
def search(request: SearchRequest):
    """벡터·BM25 후보의 RRF 결합 및 재정렬 후 원문·출처 반환."""
    question = request.question.strip()
    # 의미 검색에는 원 질문 사용, BM25에는 문서 색인과 동일한 검색어 처리 적용
    vector = encoder.encode(
        question,
        prompt_name="query",
        normalize_embeddings=True,
    )
    keywords = bm25_text(question)

    # 이름 없는 기존 형식의 벡터로 상위 20개 후보 검색
    candidates = [models.Prefetch(query=vector.tolist(), limit=CANDIDATE_LIMIT)]
    # 문장부호 등으로 검색어가 남지 않은 경우 벡터 후보만 사용
    if keywords:
        candidates.append(
            models.Prefetch(
                query=models.TextQuery(text=keywords),
                using="bm25_text",
                limit=CANDIDATE_LIMIT,
            )
        )

    # 점수 범위가 다른 두 검색 결과를 순위로 결합, 동일 포인트 ID는 하나로 통합
    # 최종 전달 수와 별개로 RRF 상위 20개 확보 후 재정렬
    result = qdrant.query_points(
        collection_name=COLLECTION,
        prefetch=candidates,
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=RERANK_CANDIDATE_LIMIT,
        with_payload=["text", "source", "page", "chunk_index"],
        with_vectors=False,
    )
    # 관련성이 높은 청크부터 요청 개수만 전달, 기본값 7개 유지
    return rerank(question, [point.payload for point in result.points], request.limit)
