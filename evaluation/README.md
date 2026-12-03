# 평가

기본 모델과 파인튜닝 모델이 같은 질문에 얼마나 정확하고 빠짐없이 답하는지 로컬에서 채점하고, Langfuse Experiments에서 나란히 비교함. Langfuse Evaluators 메뉴 등록은 쓰지 않음.

## 흐름 (`experiment.py`, 문항을 한 개씩 차례로)

1. Langfuse Dataset `korag-law-final-eval` 33문항을 불러옴
2. 답변 생성 `generate()`
   - `context_chain`이 검색 API를 한 번 호출해 상위 3개 청크(원문·순서·출처)를 만듦
   - `build_answer_chain(model)`이 답함. 모델만 바뀌고 프롬프트와 생성 설정은 같음
3. 채점 `grade_answer()`: 생성 결과와 문항 자료를 아래 평가 함수 4개에 차례로 넘겨 점수와 채점 이유를 모음 (`evaluators=[grade_answer]`)
4. 기록
   - `dataset.run_experiment()`가 모델별 Experiment로 남김
   - 검색·생성·판정 호출은 `app.tracing`으로 추적됨
   - 같은 내용을 `evaluation/results/<모델 이름>-<시각>.csv`로도 저장

## 평가 함수

| 파일 | 지표 (Langfuse 점수 이름) | 쓰는 자료 |
| --- | --- | --- |
| `retrieval.py` | ② `page_hit@1~3`, ③ `context_precision@3`, `context_precision_ranked@3` | 검색 출처, 정답 source·pages |
| `judge.py` | 정확성 `answer_correctness`, 누락 `answer_completeness`, ④ `context_recall`, ⑤ `faithfulness`, ⑥ `answer_relevance` | 질문, 생성 답변, 검색 근거, 정답, 정답 근거 원문 |
| `robustness.py` | ⑦ robustness(강건성): 문항별 `robustness`, 실험 전체 `robustness_rate` (출시 기준 90%) | 원 질문 답변, 패러프레이즈 3개 답변 |
| `operations.py` | ⑧ `input_tokens`·`output_tokens`, ⑨ `ttft_s`, ⑩ `latency_s`, `retrieval_s`, 실험 전체 `ttft_p50_s`·`ttft_p95_s`·`latency_p50_s`·`latency_p95_s` | 생성하면서 잰 시간·토큰 |

- LLM 판정 점수는 0~1이고, 채점 이유가 점수 설명(comment)에 붙음
- 그 밖의 파일
  - `metrics.py`: LLM 없는 지표 계산
  - `data.py`: `.env` 로딩, Dataset 문항의 `noised_questions`(패러프레이즈 질문 3개) 읽기·점검
  - `loss.py`: ① Validation Loss (학습 노트북용)

## 실행

```powershell
uv run python -m evaluation.experiment
```

- 평가할 모델은 `.env`의 `SERVICE_MODEL`이고, 실행 한 번에 Experiment가 하나 생김
  - `SERVICE_MODEL`은 `HF_ENDPOINT_URL`의 엔드포인트(vLLM)가 서빙하는 이름이어야 함
  - Experiment 이름은 모델 이름, 실행 이름과 CSV 파일 이름은 `<모델 이름>-<시각>`
  - 다른 모델을 평가할 때는 `.env`의 `SERVICE_MODEL`만 바꿔서 다시 실행 (예: `team01-sft`). 다른 엔드포인트에 있는 모델이면 `HF_ENDPOINT_URL`도 바꿈
- robustness(강건성)는 기본으로 켜짐: Langfuse Dataset 문항의 `noised_questions`(패러프레이즈 질문 3개, input 또는 metadata)에도 답해 채점 (생성 요청 4배). 끄려면 `--no-robustness`
  - 실행 전에 모든 문항을 점검해, `noised_questions`가 없거나 질문 3개가 아닌 문항이 있으면 생성 전에 그 문항 id로 멈춤
- `--limit N`: 앞의 N문항만 (빠른 확인용)
- 비교: Langfuse > Datasets > `korag-law-final-eval`에서 실행들을 골라 Compare

## 환경변수

`.env`는 저장소 루트를 읽고, 없으면 상위 폴더에서 찾음. 값은 둥근 따옴표(“ ”) 없이 씀.

- 필수: `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`, `RAG_SEARCH_URL`, `HF_ENDPOINT_URL`, `HF_TOKEN`, `SERVICE_MODEL`
- 판정 모델 (선택): `JUDGE_MODEL`, `JUDGE_BASE_URL`, `JUDGE_API_KEY` (OpenAI 호환)
  - `JUDGE_BASE_URL`을 비우면 OpenAI API로 보내고, `JUDGE_API_KEY`가 없으면 `OPENAI_API_KEY`를 씀
  - 판정 모델의 추론은 기본으로 끄고(`none`) temperature 0으로 채점함 (같은 답엔 같은 점수)
  - `JUDGE_REASONING_EFFORT` (선택): `low`·`medium`·`high` 등으로 추론을 켬. 이때 temperature는 보내지 않음 (gpt-6-luna 같은 추론 모델은 추론 중엔 0을 받지 않음)
    - 같은 답도 채점할 때마다 점수가 조금 다를 수 있음
    - 추론 토큰도 출력 한도 1024 안에서 쓰므로, 긴 판정은 추론만 하다 빈 응답으로 실패할 수 있음
  - `JUDGE_MODEL`이 없으면 서비스 엔드포인트의 `SERVICE_MODEL`이 temperature 0으로 채점함
  - 이때 기본 모델이 자기 답을 채점하게 되므로, 평가 대상이 아닌 모델을 권장

## 계산 기준

- **관련 청크**: 정답 PDF의 정답 쪽에서 나온 청크
- **k**: 검색 API가 돌려준 개수 (현재 `limit=3`). 설계안의 k=5·10은 API가 k를 받도록 바뀌어야 계산 가능
- **TTFT** = 검색 + 첫 답변 토큰까지, **Latency** = 검색 + 생성 끝까지
- **토큰 수**: 엔드포인트가 스트리밍 사용량을 줄 때만 기록
- **answer_correctness**: 답변 주장 중 정답·원문과 일치하는 비율 (답변 거부는 0)
- **answer_completeness**: 정답의 필수 요소 중 답변에 들어 있는 비율
- **context_recall**: 정답 주장 중 검색 지문이 뒷받침하는 비율
- **faithfulness**: 답변 주장 중 검색 지문이 뒷받침하는 비율 (주장이 없으면 1)
- **answer_relevance**: 0~4점 ÷ 4
- **robustness**: 패러프레이즈 3개 답변의 결론이 모두 원 답변과 같으면 1. 실험 평균이 결론 일치율
- **판정 실패**: 판정 요청이 실패하거나 응답을 JSON으로 읽지 못하면 그 점수만 빠지고 `[판정 실패]`가 출력됨

## 아직 없는 것

- ⑪ VRAM: 모델이 원격 엔드포인트에서 돌아 클라이언트에서 잴 수 없음
- ⑦ 세부 항목(오타·약칭·유도 질문·검색 잡음·틀린 문서)

## 시험

```powershell
uv run python -m unittest discover -s evaluation/tests -t .
```

가짜 검색기·모델로 실제 체인과 평가 함수를 돌려 확인함 (네트워크 없음).
