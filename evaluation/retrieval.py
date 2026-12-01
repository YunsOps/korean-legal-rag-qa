"""KoRAG 법률 검증 질문을 이용한 페이지 단위 검색 적중률 평가"""

import os
from pathlib import Path

import pyarrow.dataset as ds
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


# 기존 법률 청크를 적재할 때 사용한 임베딩 모델과 Qdrant 컬렉션 지정
MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
COLLECTION = "korean_legal_chunks"

# 질문 임베딩 배치 크기와 같은 검색 결과에서 비교할 순위 기준 설정
BATCH_SIZE = 16
TOP_KS = (3, 5)


def main():
    """검증 질문 로딩, Qdrant 검색, 순위별 정답 페이지 적중률 집계"""
    # 실행 위치와 관계없이 프로젝트 루트의 .env 로드 및 기존 환경변수 우선 적용
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env", override=False)

    # 전체 QA 파일 중 검증 분할에 해당하는 Parquet 조각만 선택
    qa_dir = project_root / "data" / "raw" / "qa"
    files = sorted(str(path) for path in qa_dir.glob("validation-*.parquet"))
    if not files:
        raise FileNotFoundError(f"검증용 Parquet 파일을 찾을 수 없습니다: {qa_dir}")

    # 법률 질문 원문과 정답 PDF명·페이지 번호만 평가 데이터로 추출
    rows = ds.dataset(files, format="parquet").to_table(
        columns=["question", "source", "pages"],
        filter=ds.field("category") == "law",
    ).to_pylist()

    # 프로젝트 환경변수에 설정된 주소와 API 키로 Qdrant 클라이언트 생성
    client = QdrantClient(
        url=os.environ["QDRANT_URL"],
        api_key=os.environ["QDRANT_API_KEY"],
        timeout=60,
    )

    # 실제 저장된 청크 수와 검증 질문 수 확인 및 빈 데이터 평가 방지
    count = client.count(collection_name=COLLECTION, exact=True).count
    total = len(rows)
    print(f"서버에 저장된 청크 {count:,}개 · 검증 질문 {total}개")
    if not count or not total:
        raise ValueError("검색할 청크와 검증 질문이 모두 필요합니다.")

    # 문서 적재 때와 같은 모델로 질문만 임베딩하고 Qwen 검색용 query 프롬프트 적용
    model = SentenceTransformer(MODEL_NAME)
    vectors = model.encode(
        [row["question"]["content"] for row in rows],
        prompt_name="query",
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # 순위별 적중 질문 수를 따로 누적하기 위한 집계값 초기화
    hits = {k: 0 for k in TOP_KS}
    limit = max(TOP_KS)
    for row, vector in zip(rows, vectors, strict=True):
        # 질문당 최대 순위까지 한 번 검색하고 평가에 필요한 PDF명과 페이지만 요청
        points = client.query_points(
            collection_name=COLLECTION,
            query=vector.tolist(),
            limit=limit,
            with_payload=["source", "page"],
            with_vectors=False,
        ).points

        # 상위 k개 청크에서 PDF명이 같고 페이지가 정답 쪽수 중 하나인지 확인
        # 같은 정답 페이지의 청크가 여러 번 나와도 각 k에서 질문당 한 번만 집계
        for k in TOP_KS:
            if any(
                point.payload
                and point.payload.get("source") == row["source"]
                and point.payload.get("page") in row["pages"]
                for point in points[:k]
            ):
                hits[k] += 1

    # 각 순위에서 정답 페이지를 찾은 질문 수와 전체 검증 질문 대비 비율 출력
    for k in TOP_KS:
        print(f"페이지 Hit@{k} = {hits[k]}/{total} ({hits[k] / total:.1%})")


if __name__ == "__main__":
    main()