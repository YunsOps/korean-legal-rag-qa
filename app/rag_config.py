"""색인·검색 API·서비스·평가에서 공유하는 1차 RAG 실험 설정."""

# 기존 기준선과 분리한 실험용 컬렉션 지정
COLLECTION = "korean_legal_chunks_hybrid_384"

# 임베딩 토크나이저 기준 청크 길이 및 중복 길이 지정
CHUNK_SIZE = 384
OVERLAP = 40

# 벡터·BM25 각각의 후보 수 및 결합 후 최종 전달 수 지정
CANDIDATE_LIMIT = 20
RETRIEVAL_K = 7
