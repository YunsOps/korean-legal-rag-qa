"""문서와 질문에 공통으로 적용할 BM25 검색용 텍스트 생성."""

import re
from functools import cache

from kiwipiepy import Kiwi

# 제18조·제29조의2·제1항·제2호 및 번호 사이 공백 표기의 인식
_LEGAL_REFERENCE = re.compile(r"제\s*[0-9]+\s*(?:조(?:\s*의\s*[0-9]+)?|항|호)")


@cache
def _get_kiwi() -> Kiwi:
    """첫 검색어 처리 시 분석기 로딩 및 같은 프로세스 안에서 재사용."""
    return Kiwi(num_workers=1)


def bm25_text(text: str) -> str:
    """원문을 유지한 채 BM25 색인·질의에 사용할 공백 구분 검색어 반환."""
    if not text.strip():
        return ""

    # 조문 번호가 숫자·조사 등으로 분해되지 않도록 해당 구간을 한 토큰으로 지정
    references = [
        (match.start(), match.end(), "NNP")
        for match in _LEGAL_REFERENCE.finditer(text)
    ]
    terms = []
    for token in _get_kiwi().tokenize(text, pretokenized=references):
        # 조사(J)·어미(E) 제외, 부정 의미를 지닌 부사·용언 등은 유지
        if token.tag.startswith(("J", "E")):
            continue
        # 기호류(S) 제외, 숫자(SN)·외국어(SL)·한자(SH)는 검색어로 유지
        if token.tag.startswith("S") and token.tag not in {"SN", "SL", "SH"}:
            continue
        # 제 18 조와 제18조의 표기 통일 및 영문 대소문자 통일
        terms.append(re.sub(r"\s+", "", token.form).lower())

    # BM25의 단어 빈도 계산을 위한 반복 검색어 유지
    # Qdrant의 whitespace 토크나이저에 전달할 문자열 구성
    return " ".join(terms)
