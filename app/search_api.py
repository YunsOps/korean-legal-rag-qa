"""질문 임베딩 및 청크 검색을 POST /search로 제공"""

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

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


class SearchChunk(BaseModel):
    """검색 후보의 원문과 PDF 내 위치를 정의"""
    text: str
    source: str
    page: int
    chunk_index: int


@app.post("/search", response_model=list[SearchChunk])
def search(request: SearchRequest):
    """질문을 임베딩하고 Qdrant의 유사도 순서대로 청크를 반환"""
    vector = encoder.encode(
        request.question.strip(),
        prompt_name="query",
        normalize_embeddings=True,
    )

    # 서비스와 생성 평가에 전달할 지문 수를 검색 단계에서 결정
    result = qdrant.query_points(
        collection_name="korean_legal_chunks",
        query=vector.tolist(),
        limit=3,
        with_payload=["text", "source", "page", "chunk_index"],
        with_vectors=False,
    )
    return [point.payload for point in result.points]