from collections.abc import Callable

import gradio as gr


def build_ui(answer_question: Callable[[str], dict]) -> gr.Interface:
    """질문 입력과 답변·근거 출력을 위한 화면 구성"""

    def submit_question(question: str):
        if not question or not question.strip():
            raise gr.Error("질문을 입력해 주세요.")

        result = answer_question(question)

        # 모델에 전달한 청크 순서대로 근거 표 구성
        rows = [[chunk["source"], chunk["page"]] for chunk in result["sources"]]
        return result["answer"], rows

    return gr.Interface(
        fn=submit_question,
        inputs=gr.Textbox(label="질문", lines=2),
        outputs=[
            gr.Markdown(),
            gr.Dataframe(
                label="검색 근거",
                headers=["PDF 파일명", "쪽수"],
                datatype=["str", "number"],
                interactive=False,
            ),
        ],
        title="한국어 법률 문서 질의응답",
        submit_btn="질문하기",
        clear_btn="지우기",
        flagging_mode="never",
    )