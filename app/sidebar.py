"""Streamlit 사이드바의 답변 모델 상태와 RAG 문서 목록"""

import os
from datetime import datetime
from html import escape
from urllib.parse import urljoin

import httpx
import streamlit as st


def record_endpoint_status(status: str) -> None:
    """마지막으로 관측한 결과와 시각을 현재 화면 세션에 보관"""
    st.session_state["model_observation"] = (status, datetime.now().strftime("%m/%d %H:%M"))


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
    """첫 접속 시 확인한 모델 상태와 검색 가능한 법률 문서 목록 표시"""
    with st.container(gap="xsmall"):
        st.subheader("모델 상태")
        st.text(os.getenv("SERVICE_MODEL") or "모델 미설정", width="stretch")
        # 세션의 첫 화면에서만 상태 조회, 이후 답변 성공 시 실제 응답으로 갱신
        if "model_observation" not in st.session_state:
            with st.spinner("모델 상태 확인 중…"):
                record_endpoint_status(_check_endpoint())
        status, checked_at = st.session_state["model_observation"]
        with st.container(horizontal=True, vertical_alignment="center", gap="xsmall"):
            st.badge(f"● {status}", color="blue" if status == "정상 응답" else "red")
            st.caption(f"{checked_at} 확인", width="content")

    try:
        documents = _load_documents(os.getenv("RAG_SEARCH_URL", ""))
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        st.caption("검색 문서 목록을 불러올 수 없습니다.")
        return

    if not documents:
        st.caption("검색 문서 0개")
        return
    with st.expander(f"**검색 문서** · {len(documents):,}개"):
        items = []
        for name in documents:
            # 목록에서는 법령명을 읽기 쉽게 표시하고 툴팁에는 정확한 원본 파일명 보존
            title = name[:-4] if name.lower().endswith(".pdf") else name
            title = " ".join(title.replace("_", " ").split()) or name
            items.append(f'<li title="{escape(name)}">{escape(title)}</li>')

        # 테마에 맞춘 구분선과 한글 어절 단위 줄바꿈, 키보드로도 스크롤 가능한 목록
        st.html(f"""
            <style>
                ul.rag-documents[role="list"] {{ margin: 0; padding: 0 .35rem 0 0; list-style: none;
                    max-height: min(18rem, 45vh); overflow-y: auto; scrollbar-width: thin; }}
                ul.rag-documents > li {{ margin: 0; padding: .45rem 0; font-size: .875rem;
                    font-weight: 400; line-height: 1.5; word-break: keep-all; overflow-wrap: anywhere; }}
                ul.rag-documents > li + li {{ border-top: 1px solid color-mix(in srgb, currentColor 15%, transparent); }}
            </style>
            <ul class="rag-documents" role="list" aria-label="검색 문서 목록" tabindex="0">{''.join(items)}</ul>
        """)
