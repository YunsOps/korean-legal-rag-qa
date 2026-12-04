"""대표 실행 파일: 고른 Langfuse Dataset으로 .env의 SERVICE_MODEL을 평가해 Experiment 기록

    uv run python -m evaluation.experiment --dataset final-noised            # 최종 33문항 + 강건성
    uv run python -m evaluation.experiment --dataset final-eval              # 최종 33문항, 강건성 없음
    uv run python -m evaluation.experiment --dataset dev-noised --limit 2    # 개발 문항 앞 2개만 빠르게 확인

강건성(robustness) 채점은 Dataset에 따라 고정: final-eval은 안 함, final-noised·dev-noised는 함.
평가할 모델은 .env의 SERVICE_MODEL(HF_ENDPOINT_URL이 서빙하는 이름). 다른 모델은 .env에서 이름만 바꿔 다시 실행.
문항을 한 개씩 차례로 처리함.
1. 답변 생성(generate): 서비스와 같은 context_chain이 검색 API를 한 번 불러 기본 5개 청크(원문·순서·출처)를 만들고
   build_answer_chain(model)이 5개 모두로 답함. 검색 평가도 같은 5개로 함. 모델만 바뀌고 프롬프트·생성 설정은 같음
2. 채점(grade_answer): 생성 결과와 문항 자료를 평가 함수(검색·LLM 판정·robustness(강건성)·운영)에
   차례로 넘겨 점수와 채점 이유를 모음. Langfuse Evaluators 등록 없이 evaluators=[grade_answer]로 연결
3. 기록: dataset.run_experiment()가 모델별 Experiment로 남기고(검색·모델 호출은 app.tracing으로 추적), CSV도 저장
"""

import argparse
import csv
import os
import time
from datetime import datetime
from urllib.parse import urlparse

from langchain_openai import ChatOpenAI
from langfuse import get_client

from app.rag_chain import build_answer_chain, context_chain
from app.tracing import flush_traces, trace_config
from evaluation import judge, operations, retrieval, robustness
from evaluation.data import DATASETS, RESULTS_DIR, check_noised_questions, load_env, noised_questions, require_env

# 문항마다 차례로 실행하는 평가 함수 (모든 모델에 같은 함수·설정)
EVALUATORS = (retrieval.evaluate, judge.evaluate, robustness.evaluate, operations.evaluate)

# 검색 수 = 모델 입력 수 = 검색 평가 k(Hit@1~5). 서비스 검색 API 기본값(app/search_api.py SearchRequest.limit)과 같아야 함
RETRIEVAL_K = 5


def check_retrieved(prepared: dict) -> None:
    """검색 API가 기본값으로 RETRIEVAL_K개를 돌려줬는지 (다르면 검색 서버가 이전 버전이거나 기본값이 바뀐 것)"""
    count = len(prepared["sources"])
    if count != RETRIEVAL_K:
        raise RuntimeError(f"검색 API가 {count}개를 돌려줬습니다 (평가 기준 {RETRIEVAL_K}개). "
                           "기본값 limit=5인 app/search_api.py를 검색 서버에 다시 배포했는지 확인하세요")


def build_model(model_id: str, base_url: str) -> ChatOpenAI:
    """main.py와 같은 생성 설정 + 토큰 사용량 기록(stream_usage), 일시 오류 재시도"""
    return ChatOpenAI(
        model=model_id,
        base_url=base_url.rstrip("/") + "/v1",
        api_key=os.environ["HF_TOKEN"],
        temperature=0,
        max_tokens=1024,
        max_retries=2,
        stream_usage=True,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )


def generate(question: str, answer_chain, label: str) -> dict:
    """답변 생성 함수: 검색 API 1회(기본 5개) → 5개 청크로 답변 (운영 지표용 시간·토큰도 잼)"""
    usage = operations.UsageCollector()
    start = time.perf_counter()
    prepared = context_chain.invoke(question, config=trace_config(f"{label}:context_chain"))
    retrieved = time.perf_counter()
    check_retrieved(prepared)

    config = trace_config(f"{label}:answer_chain")
    config["callbacks"].append(usage)
    parts, first_token = [], None
    for chunk in answer_chain.stream(prepared, config=config):
        if chunk.get("answer"):
            first_token = first_token or time.perf_counter()
            parts.append(chunk["answer"])
    end = time.perf_counter()

    return {
        "answer": "".join(parts).strip(),
        "context": prepared["context"],  # 모델에 준 근거 원문 (순서·출처 표시 포함)
        "sources": [
            {"rank": rank, "source": s["source"], "page": s["page"], "chunk_index": s["chunk_index"]}
            for rank, s in enumerate(prepared["sources"], start=1)
        ],
        "timing": {
            "retrieval_s": retrieved - start,
            "ttft_s": first_token - start if first_token else None,
            "latency_s": end - start,
        },
        "tokens": usage.totals(),
    }


def make_task(model: ChatOpenAI, label: str, with_paraphrases: bool = False):
    """Experiment task: 문항 질문에 한 번 답하고, with_paraphrases면 문항의 noised_questions 3개에도 한 번씩 답함"""
    answer_chain = build_answer_chain(model)

    def task(*, item, **kwargs) -> dict:
        output = generate(item.input["question"], answer_chain, label)
        if with_paraphrases:
            output["paraphrases"] = [
                {"question": q, "answer": generate(q, answer_chain, label)["answer"]}
                for q in noised_questions(item)
            ]
        return output

    return task


def grade_answer(*, input, output, expected_output, metadata, **kwargs) -> list:
    """Langfuse 평가 함수: 생성 결과와 문항 자료를 평가 함수에 차례로 넘겨 점수·채점 이유를 모음"""
    case = {
        **output,  # answer, context, sources, timing, tokens, (paraphrases)
        "question": input["question"],
        "expected_answer": expected_output,
        "reference_context": metadata.get("reference_context", ""),
        "source": metadata["source"],
        "pages": metadata["pages"],
    }
    return [evaluation for evaluate in EVALUATORS for evaluation in evaluate(case)]


def write_csv(result, path) -> None:
    """문항별 답변·출처·점수·채점 이유를 CSV로 (엑셀에서 한글이 깨지지 않게 utf-8-sig)"""
    rows = []
    for r in result.item_results:
        row = {
            "korag_id": r.item.metadata.get("korag_id"),
            "question": r.item.input["question"],
            "expected_answer": r.item.expected_output,
            "answer": r.output["answer"],
            "sources": " | ".join(f"{s['rank']}. {s['source']} {s['page']}쪽" for s in r.output["sources"]),
        }
        for e in r.evaluations:
            row[e.name] = e.value
            if e.comment:
                row[f"{e.name}_reason"] = e.comment
        rows.append(row)

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=list(DATASETS),
                        help="실험할 Langfuse Dataset. final-eval은 강건성 채점 안 함, "
                             "final-noised·dev-noised는 noised_questions 3개에도 답해 강건성 채점 (생성 4배)")
    parser.add_argument("--limit", type=int, help="앞에서부터 이 개수의 문항만 (빠른 확인용)")
    args = parser.parse_args()
    dataset_name, with_paraphrases = DATASETS[args.dataset]

    load_env()
    require_env("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL",
                "RAG_SEARCH_URL", "HF_ENDPOINT_URL", "HF_TOKEN", "SERVICE_MODEL")
    model_id, base_url = os.environ["SERVICE_MODEL"], os.environ["HF_ENDPOINT_URL"]

    dataset = get_client().get_dataset(dataset_name)
    if args.limit:
        dataset.items = dataset.items[: args.limit]
    # 생성 전 점검 (첫 문제에서 오류 하나로 멈춤): 문항 수, 패러프레이즈 질문, 검색 API가 5개를 돌려주는지
    if not dataset.items:
        raise RuntimeError(f"Dataset {dataset_name}에 문항이 없습니다")
    if with_paraphrases:
        check_noised_questions(dataset.items)
    check_retrieved(context_chain.invoke(dataset.items[0].input["question"]))
    run_name = f"{model_id}-{args.dataset}-{datetime.now():%Y%m%d-%H%M%S}"

    try:
        result = dataset.run_experiment(
            name=model_id,  # Experiment 이름 = 모델 이름
            run_name=run_name,
            description=f"{model_id} · {dataset_name} · 판정 모델 {judge.model_name()}",
            task=make_task(build_model(model_id, base_url), model_id, with_paraphrases),
            evaluators=[grade_answer],
            run_evaluators=[operations.summarize_run, robustness.summarize_run],
            max_concurrency=1,  # 한 문항씩 차례로
            metadata={
                "model": model_id,
                "endpoint": urlparse(base_url).netloc,
                "judge": judge.model_name(),
                "dataset": dataset_name,
                "robustness": str(with_paraphrases).lower(),
                "retrieval_k": str(RETRIEVAL_K),
            },
        )
        path = RESULTS_DIR / f"{run_name.replace('/', '_')}.csv"  # 모델 이름에 /가 있어도 파일 하나로
        write_csv(result, path)
        print(result.format())
        print(f"[{model_id}] {len(result.item_results)}/{len(dataset.items)}문항 완료 · CSV {path}")
    finally:
        flush_traces()


if __name__ == "__main__":
    main()
