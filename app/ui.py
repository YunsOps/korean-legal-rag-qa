import httpx
import streamlit as st

st.set_page_config(page_title="법률 문서 질의응답", page_icon="📚")
st.title("📚 법률 문서 질의응답")

# 입력 중인 질문은 폼에 보관하고 제출 시 한 번만 요청
with st.form("ask"):
    question = st.text_area("질문", placeholder="법률 문서에서 어떤 내용을 찾고 싶으세요?")
    submitted = st.form_submit_button("질문하기", type="primary")

if submitted:
    # 새 질문이 비어 있거나 요청이 실패해도 이전 답변·근거가 다시 표시되는 일 방지
    st.session_state.pop("result", None)
    question = question.strip()
    if not question:
        st.warning("질문을 입력해 주세요.")
        st.stop()

    # 같은 노트북에서 실행 중인 FastAPI에 질문 한 건 전달
    try:
        with st.spinner("근거를 찾고 답변을 작성하고 있어요…"):
            response = httpx.post(
                "http://127.0.0.1:8001/ask",
                json={"question": question},
                timeout=120,
            )
            response.raise_for_status()
            st.session_state["result"] = response.json()
    except httpx.HTTPError as exc:
        st.error(f"답변을 가져오지 못했어요. {exc}")
        st.stop()

# 화면 재실행 시 추가 API 호출 없이 현재 질문의 답변과 근거 표시
if "result" in st.session_state:
    result = st.session_state["result"]
    st.subheader("답변")
    st.markdown(result["answer"])

    # 모델에 전달한 검색 순서대로 PDF 파일명과 쪽수 표시
    with st.expander("검색 근거", expanded=True):
        for chunk in result["sources"]:
            st.write(f"📄 {chunk['source']} · {chunk['page']}쪽")
