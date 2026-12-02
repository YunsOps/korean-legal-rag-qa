# DoRA 파인튜닝 결과 (Qwen3-14B · KoRAG 법령 SFT)

작성일 2026-12-02 · 담당 오주헌 (후보 D. DoRA)

## 한 줄 요약

Colab L4(22GiB)에서 Qwen3-14B(4bit)에 DoRA(r=16)를 833개 예시로 1 epoch(105스텝) 학습했고, loss는 0.854에서 0.201로 내려갔으며, 어댑터 저장과 새 세션 복원, 개발 문항 39개 답변 생성까지 통과했습니다. 먼저 돌린 27스텝(0.25 epoch) 시험 결과는 아래 "0.25 epoch 시험 학습"에 따로 남겼습니다.

## 핵심 수치 (1 epoch 학습)

| 항목 | 값 | 비고 |
| --- | --- | --- |
| 최저 loss | 0.1426 (step 74) | 한 스텝의 값이라 대표값으로 쓰지 않음 |
| 마지막 10스텝 평균 loss | 0.2754 | 대표값으로 권장 |
| 처음 → 마지막 loss | 0.8542 → 0.2010 | 마지막 스텝도 한 스텝의 값 |
| 학습 가중치(어댑터) | 66,314,240개 | 전체의 0.45% |
| 전체 가중치 | 14,834,621,440개 | 기본 모델 + 어댑터 포함 (Unsloth 출력) |
| VRAM 최대 사용 | allocated 16.9GiB / reserved 17.1GiB | 사용 가능 22.0GiB |
| 학습 시간 | 82.6분 | 105스텝 |
| 어댑터 위치 | 40개 레이어 × 7곳 | q, k, v, o, gate, up, down |

## 학습 설정

### 모델과 방식

| 항목 | 값 |
| --- | --- |
| 기본 모델 | `unsloth/Qwen3-14B-unsloth-bnb-4bit` (4bit) |
| revision | `46105e245750aad3be7fd1d81c21cb03a0e438ed` (serve_team.py와 동일) |
| 방식 | DoRA, `use_dora=True` |
| rank r / alpha | 16 / 16 (스케일 α/r = 1) |
| dropout | 0 |
| 학습 방식 | SFT, 답변 부분에만 loss 계산 (`train_on_responses_only`) |
| 채팅 형식 | `enable_thinking=False`, 답변 끝 `<\|im_end\|>` |

### 데이터

| 항목 | 값 |
| --- | --- |
| 학습 | 833문항 / 84개 문서 (`train.jsonl`) |
| 개발 | 39문항 / 11개 문서 (`dev.jsonl`) |
| 최종 평가 | 33문항 / 6개 문서 (`final_eval.jsonl`, 학습에 사용하지 않음) |
| 분할 기준 | 문서 단위 (같은 문서가 여러 분할에 들어가지 않음) |
| 학습 토큰 | 합계 1,090,434개, 샘플 최대 1,968개 |
| 학습 대상(답변) 토큰 | 샘플당 최소 10 / 평균 70 / 최대 310 |

### 하이퍼파라미터

| 항목 | 값 |
| --- | --- |
| max_length | 2048 (서빙 한도와 동일) |
| 배치 | 1 × 기울기 누적 8 = 유효 배치 8 |
| 학습률 | 2e-4, warmup 3스텝, 선형 감소 |
| 옵티마이저 | adamw_8bit, bf16 |
| 학습량 | 1 epoch = 105스텝, 27스텝(0.25 epoch)마다 체크포인트 저장 (튜터 안내) |
| 시드 | 3407 |

### 환경

| 항목 | 값 |
| --- | --- |
| GPU | NVIDIA L4 (사용 가능 22.034GB) |
| Unsloth / Transformers | 2026.11.13 / 5.17.0 |
| PyTorch | 2.14.1+cu130 |

## 학습 결과 (1 epoch)

### loss 곡선

27스텝(0.25 epoch) 구간별 평균 loss입니다.

| 구간 | 평균 loss |
| --- | --- |
| step 1~27 | 0.381 |
| step 28~54 | 0.302 |
| step 55~81 | 0.313 |
| step 82~105 | 0.285 |

- 첫 구간에서 크게 내려가고, 이후는 0.28~0.31 부근에서 완만히 내려갑니다.
- 단일 스텝 값(마지막 0.2010, 최저 0.1426)은 스텝마다 흔들려서 구간 평균으로 봅니다.
- loss가 내려간 것은 학습 데이터를 잘 따라 쓰게 되었다는 뜻이며, 정확도가 올랐다는 근거가 아닙니다.
- Wandb 실행: run `m7y3760t` (프로젝트 `korean-legal-rag-qa`). 스텝별 곡선은 `train` 섹션에 있습니다.

### 체크포인트

`project4_dora_1ep/ckpt/` 아래 checkpoint-27, 54, 81, 105를 저장했습니다. 제출용 최종 어댑터는 `project4_dora_1ep/adapter_dora`입니다. 체크포인트는 보조 자료이며, 공식 비교에는 최종 어댑터를 씁니다.

### 속도와 메모리

환경 시험(6스텝) 기준으로 DoRA는 QLoRA보다 2.6배 느렸습니다(55초 대 21초). Unsloth의 빠른 전용 커널을 쓰지 못하고 PEFT 기본 계산을 쓰기 때문이며, 학습 시간에만 해당합니다. 본 학습 1 epoch은 82.6분이 걸렸습니다.

## 가중치와 어댑터 위치

### 구성

| 구분 | 파라미터 |
| --- | --- |
| LoRA 부분 (B·A) | 64,225,280개 |
| DoRA 크기 벡터 (magnitude) | 2,088,960개 |
| 학습 가중치 합계 | 66,314,240개 (0.45%) |
| 전체 가중치 | 14,834,621,440개 |

### 위치별 파라미터 (40개 레이어 합계, 크기 벡터 포함)

| 위치 | 이름 | 파라미터 | 비중 |
| --- | --- | --- | --- |
| q_proj | attention query | 6,758,400 | 10.2% |
| k_proj | attention key | 3,973,120 | 6.0% |
| v_proj | attention value | 3,973,120 | 6.0% |
| o_proj | attention 출력 | 6,758,400 | 10.2% |
| gate_proj | MLP gate | 15,114,240 | 22.8% |
| up_proj | MLP up | 15,114,240 | 22.8% |
| down_proj | MLP down | 14,622,720 | 22.1% |

- 어댑터는 모든 레이어의 선형층 7곳에 붙습니다. Unsloth 기본 설정이며 팀이 따로 고른 값이 아닙니다.
- MLP 세 곳이 전체의 약 68%, query와 출력이 약 20%, key와 value가 약 12%입니다.
- key와 value는 입력 5120에서 출력 1024로 줄어드는 층(그룹 쿼리 어텐션)이라 어댑터가 가장 작습니다.
- 크기 벡터 텐서는 레이어 40개 × 7곳 = 280개입니다.

## 평가 현황

| 항목 | 상태 |
| --- | --- |
| 저장한 어댑터를 새 세션에서 복원 | 통과 (`DoraLinearVariant` 확인) |
| 개발 문항 39개 답변 생성 (1 epoch 어댑터) | 완료, 25.3분 (`gen_dev_dora_1ep.jsonl`) |
| 정상 종료(`<\|im_end\|>`) | 39/39 |
| 평균 답변 길이 | 98자 (정답 평균 99자) |
| 서빙 한도(2,048토큰)로 답변이 줄어든 문항 | 0건 |
| 기본 모델과 비교 | 기본 모델 결과(`gen_dev_base.jsonl`) 수령 후 진행 |

## 0.25 epoch 시험 학습 (참고)

튜터 안내를 1 epoch 학습으로 알아듣기 전에, 27스텝(0.25 epoch)만 먼저 학습한 시험입니다. 같은 시드와 설정으로 두 번 돌렸고 결과가 거의 같았습니다.

| 항목 | 실행 1 (`project4_dora`) | 실행 2 (`project4_dora_wandb`) |
| --- | --- | --- |
| 처음 → 마지막 loss | 0.8542 → 0.3035 | 0.8542 → 0.3036 |
| 최저 loss | 0.2266 (step 18) | 0.2271 (step 18) |
| 마지막 5스텝 평균 | 0.3041 | 0.3040 |
| 시간 | 22.0분 | 21.7분 |
| 개발 문항 평균 답변 길이 | 84자 | 기록 없음 |

- Wandb 실행: https://wandb.ai/jhoh1119-organization/korean-legal-rag-qa/runs/fd0xupmh (실행 2)
- 개발 문항 답변은 `project4_dora/gen_dev_dora.jsonl`(실행 1 어댑터)입니다. 공식 비교에는 쓰지 않습니다.

## 주의할 점

- loss가 내려간 것은 정확도가 올랐다는 근거가 아닙니다. 정확도는 기본 모델 비교로 확인합니다.
- 개발 문항이 39개라 한 문항이 약 2.6%p입니다. 작은 차이는 우연일 수 있습니다.
- 최저 loss와 마지막 loss는 한 스텝(문항 8개)의 값이라 흔들립니다. 보고에는 구간 평균을 함께 씁니다.
- 현재 vLLM 0.11.0은 DoRA 어댑터를 지원하지 않습니다. 튜터님이 DoRA가 채택되면 서빙 엔드포인트를 바꿔 주시기로 했습니다.
- 어댑터가 여러 개(0.25 epoch 두 개, 1 epoch 하나)입니다. 제출과 보고는 평가에 쓴 어댑터와 같은 학습에서 나온 것이어야 합니다.

## 남은 일

1. 기본 모델 결과와 비교 (`eval_compare_dev.py`, 기본 설정이 `gen_dev_dora_1ep.jsonl`)
2. 판정 기준(2개 이상) 정해 개발 문항 전체에 판정과 근거 문장 달기 (다른 팀원 담당)
3. 체크포인트 27/54/81을 개발 문항으로 평가할지 결정 (선택)
4. Hugging Face 비공개 제출: 어댑터, 지정 토크나이저와 채팅 템플릿, 40자 커밋 SHA, 학습 기록
5. 튜터님께 DoRA 서빙 엔드포인트 변경 요청
6. 서빙 답변과 Colab 답변 비교

## 파일 위치

| 내용 | 위치 |
| --- | --- |
| 어댑터 (1 epoch, 공식) | Drive `project4_dora_1ep/adapter_dora` |
| 체크포인트 | Drive `project4_dora_1ep/ckpt/checkpoint-27, 54, 81, 105` |
| 학습 직후 답변 | Drive `project4_dora_1ep/restore_record_after_training.json` |
| 학습 기록 | 각 폴더의 `train_summary.json` |
| 개발 문항 답변 (1 epoch) | Drive `project4_dora/gen_dev_dora_1ep.jsonl` |
| 어댑터 (0.25 epoch 실행 1, 2) | Drive `project4_dora/adapter_dora`, `project4_dora_wandb/adapter_dora` |
| 학습 코드 | 레포 `training/train_dora.py` |
| 평가 코드 | 레포 `evaluation/eval_generate_dev.py`, `evaluation/eval_compare_dev.py` |
| 어댑터 점검 코드 | 레포 `training/inspect_adapter.py` |
