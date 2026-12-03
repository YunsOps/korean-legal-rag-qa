"""Streamlit 사이드바의 답변 모델 상태와 RAG 문서 목록"""

import os
from datetime import datetime
from urllib.parse import urljoin

import httpx
import streamlit as st


def record_endpoint_status(status: str) -> None:
    """마지막으로 관측한 결과와 시각을 현재 화면 세션에 보관"""
    st.session_state["endpoint_observation"] = f"{status} · {datetime.now():%m/%d %H:%M}"


def _check_endpoint() -> str:
    """답변 생성 없이 서비스에 설정된 vLLM 상태 경로를 한 번 조회"""
    endpoint = os.getenv("HF_ENDPOINT_URL")
    token = os.getenv("HF_TOKEN")
    if not endpoint or not token:
        return "연결 설정 확인 필요"
    try:
        response = httpx.get(
            f"{endpoint.rstrip('/')}/health", headers={"Authorization": f"Bearer {token}"}, timeout=4,
        )
    except httpx.TimeoutException:
        return "응답 시간 초과"
    except (httpx.HTTPError, httpx.InvalidURL):
        return "연결 확인 불가"

    if response.status_code == 200:
        return "정상 응답"
    if response.status_code == 503:
        return "일시 사용 불가 (503)"
    if response.status_code in (401, 403):
        return f"인증 확인 필요 ({response.status_code})"
    return f"상태 확인 불가 ({response.status_code})"


@st.cache_data(ttl=300, show_spinner=False)
def _load_documents(search_url: str) -> list[str]:
    """질문 입력이나 화면 갱신마다 전체 색인을 다시 읽지 않도록 문서 목록을 5분간 공유"""
    # 검색 API의 포트와 경로 접두사를 유지하고 마지막 /search만 /documents로 교체
    response = httpx.get(urljoin(search_url.rstrip("/"), "documents"), timeout=5)
    response.raise_for_status()
    documents = response.json()
    if not isinstance(documents, list) or not all(isinstance(name, str) for name in documents):
        raise ValueError("검색 API 문서 목록 형식 오류")
    return documents


def show_service_info() -> None:
    """설정된 모델, 마지막 Endpoint 응답, 실제 검색 가능한 PDF 목록 표시"""
    st.subheader("HF Endpoint")
    st.text(os.getenv("SERVICE_MODEL") or "모델 미설정", width="stretch")
    observation = st.empty()
    # 유휴 GPU를 주기적으로 깨우지 않도록 명시적인 요청에만 상태 경로 조회
    if st.button("상태 확인", type="tertiary", help="유휴 상태인 Endpoint는 조회 시 기동될 수 있습니다."):
        with st.spinner("상태 확인 중…"):
            record_endpoint_status(_check_endpoint())
    observation.caption(f"서비스 상태 · {st.session_state.get('endpoint_observation', '확인 전')}")

    st.divider()
    st.subheader("RAG 문서")
    try:
        documents = _load_documents(os.getenv("RAG_SEARCH_URL", ""))
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        st.caption("검색 서버에서 문서 목록을 불러올 수 없습니다.")
        return

    if not documents:
        st.caption("색인된 문서 0개")
        return
    with st.expander(f"색인된 문서 {len(documents):,}개"):
        # 긴 목록은 사이드바 안에서 스크롤하고 파일명은 마크다운 해석 없이 표시
        with st.container(height=240, border=False):
            st.text("\n\n".join(documents), width="stretch")
