"""KoRAG 법률 원문의 하이브리드 검색용 청크·벡터·BM25 색인 적재.

프로젝트 루트에서 모듈 실행: uv run python -m data.embed
"""

import os
from itertools import batched
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import pyarrow.dataset as ds
import pymupdf
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from app.lexical import bm25_text
from app.rag_config import CHUNK_SIZE, COLLECTION, OVERLAP


# KoRAG 학습·검증 PDF 원문을 담은 Parquet 폴더 경로
SOURCE_DIR = Path(__file__).resolve().parent / "raw" / "sources"
MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
# 한 번에 임베딩하고 Qdrant에 전송할 청크 수 지정
BATCH_SIZE = 16


def page_chunks(text, tokenizer):
    """한 페이지 안에서 겹치는 토큰 구간별로 원문 청크 생성"""
    # 특수 토큰을 제외한 본문 길이로 분할하고, 이전 청크 끝의 문맥을 다음 청크에 포함
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=True,
        max_length=CHUNK_SIZE,
        stride=OVERLAP,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
    )
    # 한글이 토큰 경계에서 깨지는 것을 막기 위해 원문의 문자 위치로 본문 추출
    for offsets in encoded["offset_mapping"]:
        if offsets:
            chunk = text[offsets[0][0] : offsets[-1][1]].strip()
            # 공백이나 줄바꿈만 남은 구간 제외
            if chunk:
                yield chunk


def law_chunks(tokenizer):
    """법률 PDF에서 페이지별 청크와 출처 정보 생성"""
    sources = ds.dataset(str(SOURCE_DIR), format="parquet")
    # 법률 자료의 파일명과 PDF 바이트만 선택하고, 큰 파일의 동시 읽기를 줄여 메모리 사용량 제한
    batches = sources.to_batches(
        columns=["name", "content"],
        filter=ds.field("category") == "law",
        batch_size=4,
        batch_readahead=1,
        fragment_readahead=1,
    )
    for batch in batches:
        for document in batch.to_pylist():
            # 디스크에 별도 파일을 만들지 않고 Parquet의 바이트로 PDF 열기
            with pymupdf.open(stream=document["content"], filetype="pdf") as pdf:
                # KoRAG 정답 쪽수와 대조할 수 있도록 실제 PDF 순서대로 1쪽부터 번호 부여
                for page_num, page in enumerate(pdf, start=1):
                    text = page.get_text("text", sort=True)
                    for index, chunk in enumerate(page_chunks(text, tokenizer)):
                        # 검색 결과의 출처와 원문 확인에 쓸 파일명·쪽수·페이지 내 청크 번호·본문 보관
                        yield {
                            "source": document["name"],
                            "page": page_num,
                            "chunk_index": index,
                            "text": chunk,
                        }


def main():
    """실행 환경 설정 및 법률 청크의 Qdrant 적재"""
    # 실행 위치와 관계없이 이 파일을 기준으로 프로젝트 루트의 .env 로드
    # PowerShell이나 Docker가 이미 설정한 값이 있으면 해당 환경변수 우선
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)

    client = QdrantClient(
        url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"], timeout=60
    )
    # 컬렉션이 없을 때만 Qwen 출력에 맞는 1,024차원 코사인 컬렉션 생성
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(size=1024, distance=models.Distance.COSINE),
        )

    # 업로드 전 컬렉션의 벡터 형식, 차원 수, 거리 함수 일치 여부 확인
    config = client.get_collection(COLLECTION).config.params.vectors
    if not isinstance(config, models.VectorParams) or (
        config.size != 1024 or config.distance != models.Distance.COSINE
    ):
        raise ValueError(f"{COLLECTION} 컬렉션에는 이름 없는 1024차원 Cosine 벡터가 필요합니다.")

    # Kiwi가 분리한 검색어를 공백 단위로 색인하여 조문 번호·숫자의 재분할 방지
    # scoring 활성화를 통한 Qdrant 내부 BM25 점수 계산 설정
    client.create_payload_index(
        collection_name=COLLECTION,
        field_name="bm25_text",
        field_schema=models.TextIndexParams(
            type=models.TextIndexType.TEXT,
            tokenizer=models.TokenizerType.WHITESPACE,
            lowercase=True,
            min_token_len=1,
            scoring=True,
        ),
        wait=True,
    )

    model = SentenceTransformer(MODEL_NAME)
    print(f"임베딩 장치: {model.device}")
    uploaded = 0
    # 문서 청크를 배치로 인코딩하고 코사인 검색에 사용할 단위 벡터로 정규화
    for batch in batched(law_chunks(model.tokenizer), BATCH_SIZE):
        vectors = model.encode(
            [chunk["text"] for chunk in batch],
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        points = []
        for chunk, vector in zip(batch, vectors, strict=True):
            # 파일명·쪽수·청크 번호로 같은 UUID를 생성해 같은 설정으로 재실행할 때 중복 방지
            key = f"korag/law/{chunk['source']}/{chunk['page']}/{chunk['chunk_index']}"
            # 임베딩·답변용 원문 보존 및 BM25 전용 검색어 필드 추가
            payload = {**chunk, "bm25_text": bm25_text(chunk["text"])}
            points.append(
                models.PointStruct(
                    id=str(uuid5(NAMESPACE_URL, key)), vector=vector.tolist(), payload=payload
                )
            )
        # 서버에서 저장 완료 응답을 받은 뒤 이번 실행의 누적 청크 수 갱신
        client.upsert(collection_name=COLLECTION, points=points, wait=True)
        uploaded += len(points)
        print(f"\r저장한 청크 {uploaded:,}개", end="", flush=True)

    if uploaded == 0:
        raise RuntimeError("저장할 청크가 없습니다. data/raw/sources를 확인하세요.")
    print(f"\n완료 · {COLLECTION} · {uploaded:,}개")


if __name__ == "__main__":
    main()
