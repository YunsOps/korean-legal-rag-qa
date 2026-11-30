"""KoRAG 법률 원문을 페이지별로 임베딩해 Qdrant에 저장"""

import os
from itertools import batched
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import pyarrow.dataset as ds
import pymupdf
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer


SOURCE_DIR = Path(__file__).resolve().parent / "raw" / "sources"
MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
COLLECTION = "korean_legal_chunks"
CHUNK_SIZE = 320
OVERLAP = 40
BATCH_SIZE = 16


def page_chunks(text, tokenizer):
    # 원문의 문자 위치로 잘라 한글이 토큰 경계에서 깨지는 것을 방지한다.
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=True,
        max_length=CHUNK_SIZE,
        stride=OVERLAP,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
    )
    for offsets in encoded["offset_mapping"]:
        if offsets:
            chunk = text[offsets[0][0] : offsets[-1][1]].strip()
            if chunk:
                yield chunk


def law_chunks(tokenizer):
    sources = ds.dataset(str(SOURCE_DIR), format="parquet")
    batches = sources.to_batches(
        columns=["name", "content"],
        filter=ds.field("category") == "law",
        batch_size=4,
        batch_readahead=1,
        fragment_readahead=1,
    )
    for batch in batches:
        for document in batch.to_pylist():
            with pymupdf.open(stream=document["content"], filetype="pdf") as pdf:
                for page_num, page in enumerate(pdf, start=1):
                    text = page.get_text("text", sort=True)
                    for index, chunk in enumerate(page_chunks(text, tokenizer)):
                        yield {
                            "source": document["name"],
                            "page": page_num,
                            "chunk_index": index,
                            "text": chunk,
                        }


def main():
    client = QdrantClient(
        url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"], timeout=60
    )
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(size=1024, distance=models.Distance.COSINE),
        )
    config = client.get_collection(COLLECTION).config.params.vectors
    if not isinstance(config, models.VectorParams) or (
        config.size != 1024 or config.distance != models.Distance.COSINE
    ):
        raise ValueError(f"{COLLECTION} 컬렉션에는 이름 없는 1024차원 Cosine 벡터가 필요합니다.")

    model = SentenceTransformer(MODEL_NAME)
    print(f"임베딩 장치: {model.device}")
    uploaded = 0
    for batch in batched(law_chunks(model.tokenizer), BATCH_SIZE):
        vectors = model.encode(
            [chunk["text"] for chunk in batch],
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        points = []
        for chunk, vector in zip(batch, vectors, strict=True):
            key = f"korag/law/{chunk['source']}/{chunk['page']}/{chunk['chunk_index']}"
            points.append(
                models.PointStruct(
                    id=str(uuid5(NAMESPACE_URL, key)), vector=vector.tolist(), payload=chunk
                )
            )
        client.upsert(collection_name=COLLECTION, points=points, wait=True)
        uploaded += len(points)
        print(f"\r저장한 청크 {uploaded:,}개", end="", flush=True)

    if uploaded == 0:
        raise RuntimeError("저장할 청크가 없습니다. data/raw/sources를 확인하세요.")
    print(f"\n완료 · {COLLECTION} · {uploaded:,}개")


if __name__ == "__main__":
    main()