import os

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

load_dotenv()

app = FastAPI()

# 서버 시작 시 임베딩 모델과 Qdrant 클라이언트를 한 번만 초기화
encoder = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
qdrant = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ["QDRANT_API_KEY"],
)


class SearchRequest(BaseModel):
    question: str = Field(pattern=r"\S")  # 공백뿐인 질문 방지


class SearchChunk(BaseModel):
    text: str
    source: str
    page: int
    chunk_index: int


@app.post("/search", response_model=list[SearchChunk])
def search(request: SearchRequest):
    # 기존 검색 평가와 같은 query 프롬프트 및 벡터 정규화 적용
    vector = encoder.encode(
        request.question.strip(),
        prompt_name="query",
        normalize_embeddings=True,
    )

    result = qdrant.query_points(
        collection_name="korean_legal_chunks",
        query=vector.tolist(),
        limit=5,
        with_payload=["text", "source", "page", "chunk_index"],
        with_vectors=False,
    )
    return [point.payload for point in result.points]