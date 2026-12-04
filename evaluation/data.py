"""평가 환경변수와 robustness(강건성)용 패러프레이즈 질문 (Langfuse Dataset 문항의 noised_questions)"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"

# 실험에 고를 수 있는 Langfuse Dataset: --dataset 이름 → (Dataset 이름, robustness(강건성) 채점 여부)
# 강건성은 Dataset마다 고정: noised Dataset에만 패러프레이즈 질문(noised_questions)이 있음
DATASETS = {
    "final-eval": ("korag-law-final-eval", False),  # 최종 평가 33문항, 강건성 채점 안 함
    "final-noised": ("korag-law-final-eval-noised", True),  # 최종 평가 33문항 + 패러프레이즈, 강건성 채점
    "dev-noised": ("korag-law-dev-noised", True),  # 개발 39문항 + 패러프레이즈, 강건성 채점
}
# robustness(강건성)용 패러프레이즈 질문: 문항의 input 또는 metadata에 이 키로 3개씩 들어 있음
NOISED_KEY, NOISED_COUNT = "noised_questions", 3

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


def noised_questions(item) -> list[str]:
    """Langfuse Dataset 문항의 noised_questions(패러프레이즈 질문 3개)를 input 또는 metadata에서 읽음

    키가 없거나, 질문 3개짜리 문자열 목록이 아니거나, input·metadata 값이 서로 다르면 문항 id를 담아 중단
    """
    found = {
        place: value[NOISED_KEY]
        for place, value in (("input", item.input), ("metadata", item.metadata))
        if isinstance(value, dict) and NOISED_KEY in value
    }
    key = (item.metadata or {}).get("korag_id") or getattr(item, "id", "?")
    if not found:
        raise RuntimeError(f"문항 {key}: Dataset 문항의 input·metadata 어디에도 {NOISED_KEY}가 없습니다")
    values = list(found.values())
    if len(values) == 2 and values[0] != values[1]:
        raise RuntimeError(f"문항 {key}: input과 metadata의 {NOISED_KEY} 값이 서로 다릅니다")
    questions = values[0]
    if not isinstance(questions, list) or len(questions) != NOISED_COUNT:
        shape = f"{len(questions)}개 목록" if isinstance(questions, list) else type(questions).__name__
        raise RuntimeError(f"문항 {key}: {NOISED_KEY}는 질문 {NOISED_COUNT}개 목록이어야 합니다 (지금: {shape})")
    blank = [i for i, q in enumerate(questions, 1) if not (isinstance(q, str) and q.strip())]
    if blank:
        raise RuntimeError(f"문항 {key}: {NOISED_KEY}의 {', '.join(map(str, blank))}번째 질문이 비었거나 문자열이 아닙니다")
    return [q.strip() for q in questions]


def check_noised_questions(items) -> None:
    """실행 전 점검: 모든 문항에 패러프레이즈 질문 3개가 있는지 (첫 문제 문항에서 오류 하나로 중단)"""
    for item in items:
        noised_questions(item)
