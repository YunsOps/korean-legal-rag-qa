"""평가 환경변수와 robustness(강건성)용 패러프레이즈 질문"""

import os
from pathlib import Path

import pyarrow.dataset as ds
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QA_DIR = PROJECT_ROOT / "data" / "raw" / "qa"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"

# Langfuse Datasets에 등록된 최종 평가 문항 (33문항)
LANGFUSE_DATASET = "korag-law-final-eval"

# 문서에서 복사할 때 섞여 들어오기 쉬운 둥근 따옴표 (값에 그대로 들어가 URL·인증 헤더가 깨짐)
_SMART_QUOTES = ("“", "”", "‘", "’")


def load_env() -> Path | None:
    """프로젝트 루트의 .env를 읽고, 없으면 상위 폴더에서 가장 가까운 .env를 읽음 (이미 설정된 값 우선)"""
    for folder in (PROJECT_ROOT, *PROJECT_ROOT.parents):
        path = folder / ".env"
        if path.is_file():
            load_dotenv(path, override=False)
            return path
    return None


def require_env(*keys: str) -> None:
    """필요한 환경변수가 비었거나 둥근 따옴표가 섞였으면 값은 숨기고 키 이름만 알려 주며 중단"""
    missing = [key for key in keys if not os.environ.get(key)]
    quoted = [key for key in keys if any(q in os.environ.get(key, "") for q in _SMART_QUOTES)]
    problems = []
    if missing:
        problems.append(f"값이 없음: {', '.join(missing)}")
    if quoted:
        problems.append(f"둥근 따옴표(“ ”) 포함: {', '.join(quoted)} → .env에서 따옴표를 지우거나 곧은 따옴표(\")로 바꾸세요")
    if problems:
        raise RuntimeError("환경변수를 확인하세요. " + " / ".join(problems))


def load_noised_questions(split: str = "validation") -> dict[str, list[str]]:
    """KoRAG 문항 id별 패러프레이즈 질문 3개 (평가 데이터셋은 KoRAG validation에서 만들어짐)"""
    files = sorted(str(path) for path in QA_DIR.glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"KoRAG QA Parquet 파일이 없습니다: {QA_DIR / f'{split}-*.parquet'}")
    table = ds.dataset(files, format="parquet").to_table(
        columns=["id", "question"], filter=ds.field("category") == "law"
    )
    return {row["id"]: list(row["question"]["noised_questions"] or []) for row in table.to_pylist()}
