import json
import re
from collections.abc import Iterator
from contextlib import ExitStack
from time import perf_counter

import httpx
import streamlit as st

st.set_page_config(page_title="법률 문서 질의응답", initial_sidebar_state="auto")


def read_step(lines: Iterator[str], expected: str) -> dict:
    """서버에서 보낸 한 단계의 실제 처리 시간과 결과 수신"""
    line = next(lines, None)
    if not line:
        raise ValueError("처리가 끝나기 전에 서버 응답이 종료됐어요.")
    step = json.loads(line)
    if not isinstance(step, dict) or step.get("stage") not in (expected, "error"):
        raise ValueError("서버의 처리 단계 순서를 확인할 수 없어요.")
    if step["stage"] == "error":
        label = "근거 검색" if expected == "retrieval" else "답변 생성"
        raise ValueError(f"{label} 단계에서 실패했어요 ({step['seconds']:.2f}초).")
    return step


def show_answer_details(result: dict) -> None:
    """답변 시간과 모델 토큰 사용량을 작은 한 줄로 표시"""
    times = [
        f"{label} {result[key]:.2f}초"
        for key, label in (
            ("elapsed_seconds", "전체"), ("retrieval_seconds", "검색"), ("generation_seconds", "생성")
        )
        if result.get(key) is not None
    ]
    usage = result.get("token_usage") or {}
    token_text = "토큰 미제공"
    if usage:
        counts = []
        for key, label in (("prompt_tokens", "입력"), ("completion_tokens", "출력"), ("total_tokens", "총")):
            count = usage.get(key)
            counts.append(f"{label} {count:,}" if count is not None else f"{label} 미제공")
        token_text = "토큰 " + " · ".join(counts)
    details = " | ".join(part for part in (" · ".join(times), token_text) if part)
    # 모바일에서는 글자 간격을 줄이고, 긴 수치가 넘칠 때만 이 줄에 가로 스크롤 허용
    st.html(f"""
        <style>
            .answer-details {{ margin: 0; font-size: .8rem; line-height: 1.5; opacity: .72;
                white-space: nowrap; overflow-x: auto; font-variant-numeric: tabular-nums; }}
            @media (max-width: 40rem) {{
                .answer-details {{ font-size: .75rem; word-spacing: -.1rem; letter-spacing: -.01rem; }}
            }}
        </style>
        <p class="answer-details">{details}</p>
    """)


# 입력 중에는 브라우저에서만 공백을 검사하고, 전송 시에만 Streamlit으로 질문 전달
question_input = st.components.v2.component(
    "legal_question_input",
    html="""
        <label for="legal-question">질문 입력</label>
        <form>
            <textarea id="legal-question" name="question" rows="2"></textarea>
            <button type="submit" aria-label="질문 전송" title="전송 (Enter)" disabled>↑</button>
        </form>
    """,
    css="""
        label { display: block; margin-bottom: .4rem; font-weight: 600; }
        form { display: flex; align-items: flex-end; gap: .5rem; padding: .75rem;
               border: 1px solid var(--st-border-color, #8888); border-radius: 1rem; }
        form:focus-within { border-color: var(--st-primary-color); }
        textarea { flex: 1; min-width: 0; border: 0; outline: 0; resize: vertical;
                   font: inherit; line-height: 1.6; color: inherit; background: transparent; }
        button { width: 2.75rem; height: 2.75rem; flex: none; border: 0; border-radius: 50%;
                 font: inherit; font-size: 1.25rem; cursor: pointer;
                 color: var(--st-background-color); background: var(--st-text-color); }
        button:disabled { opacity: .3; cursor: default; }
    """,
    js="""
        export default function({ parentElement, data, setTriggerValue }) {
            const form = parentElement.querySelector("form");
            const input = form.elements.question;
            const send = form.querySelector("button");
            const update = () => { send.disabled = !input.value.trim(); };

            if (data.reset) form.reset();
            update();
            input.oninput = update;
            // 한글 조합 확정과 Shift+Enter 줄바꿈을 제외한 Enter만 전송 처리
            input.onkeydown = (event) => {
                if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
                    event.preventDefault();
                    if (!send.disabled) form.requestSubmit();
                }
            };
            form.onsubmit = (event) => {
                event.preventDefault();
                const question = input.value.trim();
                if (!question) return;
                form.reset();
                update();
                setTriggerValue("send", question);
            };
        }
    """,
)

# 브라우저 세션 안에서만 최근 질문과 당시의 답변·검색 근거 보관
recent = st.session_state.setdefault("recent_questions", {})
previous = st.session_state.get("result", {})
if not recent and previous.get("question"):
    recent[previous["question"]] = previous
reset = st.sidebar.button("새 질문", width="stretch")
if reset:
    st.session_state.pop("result", None)

st.title("법률 문서 질의응답")
entry = question_input(key="legal_question", data={"reset": reset}, on_send_change=lambda: None)
question = (entry.send or "").strip()

# 답변을 기다리는 동안에도 어떤 질문의 결과인지 확인할 수 있도록 표시
submitted_question = question or st.session_state.get("result", {}).get("question")
if submitted_question:
    with st.container(gap=None):
        st.markdown("**보낸 질문**")
        st.text(submitted_question, width="stretch")

output = st.empty()
if question:
    # 새 요청 실패 시 이전 질문의 답변과 근거가 다시 표시되는 일 방지
    st.session_state.pop("result", None)
    started_at = perf_counter()
    try:
        # 두 단계가 같은 HTTP 연결을 사용하도록 최종 응답까지 스트림 유지
        with ExitStack() as stack:
            with st.spinner("근거 검색 중…", show_time=True):
                response = stack.enter_context(
                    httpx.stream(
                        "POST",
                        "http://127.0.0.1:8001/ask/stream",
                        json={"question": question},
                        timeout=120,
                    )
                )
                response.raise_for_status()
                lines = response.iter_lines()
                retrieval = read_step(lines, "retrieval")

            output.caption(f"근거 검색 완료 · {retrieval['seconds']:.2f}초")
            with st.spinner("답변 생성 중…", show_time=True):
                generation = read_step(lines, "generation")
            result = {
                **generation["result"],
                "question": question,
                "retrieval_seconds": retrieval["seconds"],
                "generation_seconds": generation["seconds"],
                # 화면에서 요청을 시작해 최종 응답을 받을 때까지의 전체 시간
                "elapsed_seconds": perf_counter() - started_at,
                "token_usage": generation.get("token_usage"),
            }
            st.session_state["result"] = result
            # 같은 질문을 다시 보내면 최신 결과로 교체하고 최근 다섯 건 유지
            recent.pop(question, None)
            recent[question] = result
            if len(recent) > 5:
                del recent[next(iter(recent))]
    except (httpx.HTTPError, ValueError) as exc:
        output.error(f"답변을 가져오지 못했어요. {exc}")

if "result" in st.session_state:
    result = st.session_state["result"]
    with output.container():
        with st.container(border=True, gap="xsmall"):
            st.subheader("답변")
            st.markdown(result["answer"])
            show_answer_details(result)

        sources = result["sources"]
        st.subheader(f"검색 근거 {len(sources)}건")
        if not sources:
            st.caption("검색된 근거가 없습니다.")
        # 긴 파일명에서도 쪽수를 바로 확인하도록 검색 순위와 쪽수를 먼저 표시
        for rank, chunk in enumerate(sources, start=1):
            with st.expander(f"근거 {rank} · **{chunk['page']}쪽** · {chunk['source']}"):
                st.text(chunk["text"], width="stretch")

with st.sidebar:
    st.subheader("최근 질문")
    if not recent:
        st.caption("아직 보낸 질문이 없어요.")
    for past_question in reversed(recent):
        # 질문 속 링크나 강조 기호도 버튼에 일반 텍스트로 표시
        label = re.sub(r"([\\`*_\[\]<>~$])", r"\\\1", " ".join(past_question.split()))
        st.button(
            label, key=f"recent:{past_question}", type="tertiary", width="stretch", wrap=False,
            on_click=st.session_state.update, kwargs={"result": recent[past_question]},
        )
