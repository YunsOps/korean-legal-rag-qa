"""robust_final_eval 132개 질문(원 질문 33 + 패러프레이즈 99)의 서비스 입력을 팀 서버 없이 다시 만듦.

팀 검색 서버(Qdrant 포함)가 내려가 있어서, 같은 원문·청크·임베딩·BM25 검색어·RRF·재정렬 코드로
이 PC에서 색인을 다시 만들고 app/search_api.py의 search()와 같은 순서로 검색함.
서비스와 다른 점
- 벡터 검색: Qdrant HNSW 대신 전체 코사인 계산 (6천여 청크라 근삿값 차이 거의 없음)
- BM25: Qdrant 서버의 공백 토크나이저 색인 대신 같은 공식(k1 1.2, b 0.75)을 직접 계산
- 동점 순서: RRF·BM25 점수가 같을 때 순서가 서버와 다를 수 있음
- reference_context(정답 근거 원문): Langfuse 문항 metadata 대신 정답 쪽 전체 원문

실행 (프로젝트 루트): uv run python -m training.dpo_eval.build_prompts <캐시 폴더>
"""

import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
import pymupdf

from app.lexical import bm25_text
from app.rag_config import CANDIDATE_LIMIT, RERANK_CANDIDATE_LIMIT, RETRIEVAL_K
from app.reranker import rerank
from data.embed import BATCH_SIZE, MODEL_NAME, SOURCE_DIR, law_chunks

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "data" / "robust_final_eval.jsonl"
OUT = Path(__file__).resolve().parent / "final_prompts.jsonl"
RRF_K = 2          # Qdrant FusionQuery RRF 기본 상수
K1, B = 1.2, 0.75  # Qdrant BM25 기본값


def build_index(cache: Path, encoder):
    """청크와 단위 벡터 (캐시가 있으면 다시 임베딩하지 않음)"""
    chunks_path, vectors_path = cache / "chunks.jsonl", cache / "vectors.npy"
    if chunks_path.exists() and vectors_path.exists():
        chunks = [json.loads(line) for line in chunks_path.open(encoding="utf-8")]
        return chunks, np.load(vectors_path)
    chunks = list(law_chunks(encoder.tokenizer))
    t0 = time.time()
    vectors = encoder.encode([c["text"] for c in chunks], batch_size=BATCH_SIZE,
                             normalize_embeddings=True, show_progress_bar=True)
    print(f"청크 {len(chunks):,}개 임베딩 {(time.time() - t0) / 60:.1f}분")
    for c in chunks:
        c["bm25_text"] = bm25_text(c["text"])
    with chunks_path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    np.save(vectors_path, vectors.astype(np.float32))
    return chunks, vectors.astype(np.float32)


class Bm25:
    """Qdrant 텍스트 색인(공백 토크나이저, 소문자)의 BM25 점수"""

    def __init__(self, texts):
        self.freqs = [Counter(t.lower().split()) for t in texts]
        lengths = [sum(f.values()) for f in self.freqs]
        self.docs = [i for i, n in enumerate(lengths) if n]          # 토큰이 하나라도 있는 청크가 말뭉치
        avg = sum(lengths[i] for i in self.docs) / len(self.docs)
        self.norm = {i: K1 * (1 - B + B * lengths[i] / avg) for i in self.docs}
        self.df = Counter(term for i in self.docs for term in self.freqs[i])

    def top(self, query: str, limit: int) -> list[int]:
        terms = set(query.lower().split())
        n = len(self.docs)
        idf = {t: math.log((n - self.df[t] + 0.5) / (self.df[t] + 0.5) + 1) for t in terms}
        scores = {}
        for i in self.docs:
            s = sum(idf[t] * tf * (K1 + 1) / (tf + self.norm[i]) for t in terms if (tf := self.freqs[i][t]))
            if s > 0:
                scores[i] = s
        return sorted(scores, key=lambda i: (-scores[i], i))[:limit]


def search(question, chunks, vectors, bm25, encoder):
    """app/search_api.py search()와 같은 순서: 벡터·BM25 후보 20개씩 → RRF 상위 20개 → 재정렬 상위 7개"""
    question = question.strip()
    q = encoder.encode(question, prompt_name="query", normalize_embeddings=True)
    dense = np.argsort(-(vectors @ q), kind="stable")[:CANDIDATE_LIMIT].tolist()
    keywords = bm25_text(question)
    lists = [dense] + ([bm25.top(keywords, CANDIDATE_LIMIT)] if keywords else [])
    fused = {}
    for ranked in lists:
        for rank, i in enumerate(ranked):
            fused[i] = fused.get(i, 0.0) + 1 / (rank + RRF_K)
    candidates = sorted(fused, key=lambda i: -fused[i])[:RERANK_CANDIDATE_LIMIT]
    payloads = [{k: chunks[i][k] for k in ("text", "source", "page", "chunk_index")} for i in candidates]
    return rerank(question, payloads, RETRIEVAL_K)


def gold_pages_text(names_pages):
    """정답 PDF의 정답 쪽 원문 (색인과 같은 추출 방식)"""
    wanted = {name for name, _ in names_pages}
    texts = {}
    table = ds.dataset(str(SOURCE_DIR), format="parquet").to_table(
        columns=["name", "content"], filter=ds.field("name").isin(list(wanted)))
    for doc in table.to_pylist():
        with pymupdf.open(stream=doc["content"], filetype="pdf") as pdf:
            texts[doc["name"]] = [page.get_text("text", sort=True) for page in pdf]
    missing = wanted - texts.keys()
    assert not missing, f"원문에 없는 정답 PDF: {missing}"
    return texts


def main():
    from sentence_transformers import SentenceTransformer

    cache = Path(sys.argv[1])
    cache.mkdir(parents=True, exist_ok=True)
    encoder = SentenceTransformer(MODEL_NAME)
    chunks, vectors = build_index(cache, encoder)
    bm25 = Bm25([c["bm25_text"] for c in chunks])
    items = [json.loads(line) for line in EVAL.open(encoding="utf-8")]
    assert len(items) == 33 and all(len(r["noised_questions"]) == 3 for r in items), "robust_final_eval 형식이 다릅니다"
    pages = gold_pages_text([(r["source"], p) for r in items for p in r["pages"]])

    rows, t0 = [], time.time()
    for n, item in enumerate(items, 1):
        reference_context = "\n\n".join(pages[item["source"]][p - 1].strip() for p in item["pages"])
        for kind, question in [("original", item["question"])] + [
                (f"para{i}", q) for i, q in enumerate(item["noised_questions"], 1)]:
            found = search(question, chunks, vectors, bm25, encoder)
            assert len(found) == RETRIEVAL_K, f"{item['id']} {kind}: 검색 결과 {len(found)}개"
            rows.append({
                "id": item["id"], "kind": kind, "question": question, "type": item["type"],
                "expected_answer": item["reference"], "reference_context": reference_context,
                "source": item["source"], "pages": item["pages"],
                "context": "\n\n".join(f"[{c['source']} · {c['page']}쪽]\n{c['text']}" for c in found),
                "sources": [{"rank": r, "source": c["source"], "page": c["page"], "chunk_index": c["chunk_index"]}
                            for r, c in enumerate(found, 1)],
            })
        print(f"\r{n}/{len(items)}문항 검색 · {(time.time() - t0) / 60:.1f}분", end="", flush=True)

    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    originals = [r for r in rows if r["kind"] == "original"]
    hit = sum(any(s["source"] == r["source"] and s["page"] in r["pages"] for s in r["sources"]) for r in originals)
    print(f"\n저장 {OUT.name}: {len(rows)}개 질문 · 원 질문 정답 쪽 포함 {hit}/{len(originals)}"
          f" · sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
