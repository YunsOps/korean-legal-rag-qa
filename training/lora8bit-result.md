# 8bit LoRA 파인튜닝 결과 (Qwen3-14B · KoRAG 법령 SFT)

작성일 2026-12-08 · 후보 B. 8bit LoRA

## 한 줄 요약

Colab L4(22GiB)에서 Qwen3-14B(16bit 원본을 8bit로 로드)에 LoRA(r=16)를 833개 예시로 1 epoch(105스텝) 학습했습니다. loss는 0.922에서 0.201로 내려갔습니다. 체크포인트 4개를 개발 문항 39개로 비교해 dev loss가 가장 낮은 checkpoint-105(최종 어댑터와 같은 파일)를 제출 대상으로 골랐습니다.

## 핵심 수치

| 항목 | 값 | 비고 |
| --- | --- | --- |
| 선택한 어댑터 | checkpoint-105 = `adapter_lora8bit` | dev loss 최저, 파일 SHA256 일치 확인 |
| dev loss (선택 어댑터) | 0.2519 | 기본 모델 0.7215 |
| 마지막 10스텝 평균 학습 loss | 0.2750 | 대표값으로 권장 |
| 처음 → 마지막 학습 loss | 0.9216 → 0.2007 | 한 스텝의 값 |
| 최저 학습 loss | 0.1448 (step 74) | 한 스텝의 값이라 대표값으로 쓰지 않음 |
| 전체 105스텝 평균 학습 loss | 0.3254 | |
| 학습 가중치(어댑터) | 64,225,280개 | 전체의 0.43% |
| VRAM 최대 사용 | allocated 18.56GiB / reserved 18.7GiB | 사용 가능 22.0GiB |
| 학습 시간 | 44.4분 | 105스텝, 약 25초/스텝 |
| ADAPTER_SHA256 | `8f52b89f7363b9deaf226db4c73bb1d579d6cab88423f67cdef8ad4c8c0b90de` | |
| HF 제출 | `aicampusLLM/team04` · `lora8bit-chj-r16-step105` · 커밋 `e677aebd35a6fac9b1028a273f81b3a35fdbe514` | |

## 학습 설정

### 모델과 방식

| 항목 | 값 |
| --- | --- |
| 기본 모델 | `unsloth/Qwen3-14B` (16bit 원본, `load_in_8bit=True`로 로드) |
| revision | `b8755c0b498d7b538068383748d6dc20397b4d1f` |
| 팀 기준 모델 | `unsloth/Qwen3-14B-unsloth-bnb-4bit` @ `46105e245750aad3be7fd1d81c21cb03a0e438ed` (이미 4bit 양자화된 저장소라 8bit로 올릴 수 없어 원본을 씀) |
| 토크나이저 | 학습에 쓴 원본 `tokenizer.json`이 팀 기준 파일과 바이트까지 같음 (SHA256 `aeb13307…`). 저장본은 바이트만 다르고 토큰화 결과는 같음 (아래 "토크나이저 파일 검증") |
| 채팅 템플릿 | 팀 기준 템플릿으로 교체. 원본과 차이는 `content`가 None일 때 처리 3줄뿐이며, 학습 문항 833개 모두 렌더링 결과 동일 확인 |
| 방식 | LoRA, `use_dora=False`, `use_rslora=False` |
| rank r / alpha | 16 / 16 (스케일 α/r = 1) |
| dropout | 0 |
| 어댑터 위치 | 40개 레이어 × 7곳 (q, k, v, o, gate, up, down) |
| 학습 방식 | SFT, 답변 부분에만 loss 계산 (`train_on_responses_only`) |
| 채팅 형식 | `enable_thinking=False`, 답변 끝 `<\|im_end\|>` |

### 데이터

| 항목 | 값 |
| --- | --- |
| 학습 | 833문항 (`train.jsonl`, sha256 앞 16자 `03d5a0c6c0297e3d`) |
| 개발 | 39문항 (`dev.jsonl`, `409cc87296b4f49b`) |
| 최종 평가 | 33문항 (`final_eval.jsonl`, `ee12a86179e8051b`, 학습·선택에 사용하지 않음) |
| 학습 토큰 | 합계 1,090,434개, 샘플 최대 1,968개 |
| 학습 대상(답변) 토큰 | 샘플당 최소 10 / 평균 70 / 최대 310 |
| 사전 점검 | `<\|im_end\|>` 누락 0건, 정답 문장 불일치 0건 |

### 하이퍼파라미터 (팀 공통)

| 항목 | 값 |
| --- | --- |
| max_length | 2048 |
| 배치 | 1 × 기울기 누적 8 = 유효 배치 8 |
| 학습률 | 2e-4, warmup 3스텝, 선형 감소 |
| 옵티마이저 | adamw_8bit, bf16 |
| 학습량 | 1 epoch = 105스텝, 27스텝(0.25 epoch)마다 체크포인트 저장 |
| 시드 | 3407 |
| 기록 | W&B 없이 학습 (`report_to="none"`). loss는 `train_summary.json`과 체크포인트의 `trainer_state.json`에 남김 |

### 환경

| 항목 | 값 |
| --- | --- |
| GPU | NVIDIA L4 (Colab Pro, 사용 가능 22.0GiB) |
| Unsloth / Transformers | 2026.11.13 / 5.17.0 |
| PyTorch | 2.14.1+cu130 |
| TRL / PEFT / bitsandbytes | 1.15.0 / 0.22.0 / 0.50.2 |

## 학습 loss (1 epoch)

### 구간별 평균

27스텝(0.25 epoch) 구간별 평균입니다. DoRA는 같은 데이터·설정의 후보 D 결과입니다.

| 구간 | 8bit LoRA | DoRA (참고) |
| --- | --- | --- |
| step 1~27 | 0.402 | 0.381 |
| step 28~54 | 0.301 | 0.302 |
| step 55~81 | 0.311 | 0.313 |
| step 82~105 | 0.283 | 0.285 |

- 처음 4스텝은 0.82~0.98이고, step 5부터 0.5 아래로 크게 내려갑니다. 이후는 0.28~0.31 부근에서 완만히 내려갑니다.
- 첫 구간만 DoRA보다 높고, 나머지 구간은 거의 같습니다.
- 한 스텝(문항 8개) 값은 흔들림이 커서 구간 평균으로 봅니다(최저 0.1448, 최고 0.9768).

### 스텝별 loss (105스텝 전체)

출처는 `train_summary.json`의 `loss_history`이며, 같은 값을 레포 `training/lora8bit_loss_history.json`에 저장했습니다. 표는 열 방향으로 읽습니다(1~21, 22~42, …).

| step | loss | step | loss | step | loss | step | loss | step | loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.9216 | 22 | 0.2221 | 43 | 0.2481 | 64 | 0.3304 | 85 | 0.3025 |
| 2 | 0.8587 | 23 | 0.3190 | 44 | 0.3359 | 65 | 0.3127 | 86 | 0.4519 |
| 3 | 0.9768 | 24 | 0.2264 | 45 | 0.2769 | 66 | 0.3349 | 87 | 0.3001 |
| 4 | 0.8174 | 25 | 0.3104 | 46 | 0.3544 | 67 | 0.2238 | 88 | 0.3021 |
| 5 | 0.4645 | 26 | 0.3270 | 47 | 0.3496 | 68 | 0.2464 | 89 | 0.3897 |
| 6 | 0.4198 | 27 | 0.3029 | 48 | 0.3963 | 69 | 0.4800 | 90 | 0.1951 |
| 7 | 0.4916 | 28 | 0.2906 | 49 | 0.2466 | 70 | 0.1804 | 91 | 0.2450 |
| 8 | 0.2579 | 29 | 0.2863 | 50 | 0.3831 | 71 | 0.3437 | 92 | 0.2862 |
| 9 | 0.3276 | 30 | 0.2682 | 51 | 0.2659 | 72 | 0.3282 | 93 | 0.2936 |
| 10 | 0.4083 | 31 | 0.2325 | 52 | 0.3120 | 73 | 0.3485 | 94 | 0.2235 |
| 11 | 0.3601 | 32 | 0.4150 | 53 | 0.4482 | 74 | 0.1448 | 95 | 0.2000 |
| 12 | 0.3192 | 33 | 0.3003 | 54 | 0.2914 | 75 | 0.3070 | 96 | 0.3548 |
| 13 | 0.2903 | 34 | 0.1833 | 55 | 0.2451 | 76 | 0.2828 | 97 | 0.2739 |
| 14 | 0.3476 | 35 | 0.2504 | 56 | 0.2439 | 77 | 0.3459 | 98 | 0.2794 |
| 15 | 0.2689 | 36 | 0.2391 | 57 | 0.3599 | 78 | 0.3666 | 99 | 0.2740 |
| 16 | 0.2414 | 37 | 0.1627 | 58 | 0.3764 | 79 | 0.3712 | 100 | 0.2954 |
| 17 | 0.2963 | 38 | 0.3961 | 59 | 0.3175 | 80 | 0.3622 | 101 | 0.2367 |
| 18 | 0.2267 | 39 | 0.3408 | 60 | 0.3316 | 81 | 0.3867 | 102 | 0.2926 |
| 19 | 0.3973 | 40 | 0.2402 | 61 | 0.2710 | 82 | 0.2881 | 103 | 0.2635 |
| 20 | 0.2323 | 41 | 0.2734 | 62 | 0.3526 | 83 | 0.3532 | 104 | 0.2794 |
| 21 | 0.2274 | 42 | 0.3351 | 63 | 0.1982 | 84 | 0.2125 | 105 | 0.2007 |

## 최적 체크포인트 선택 기록

### 왜 추가했나

학습 중에는 개발 문항 평가를 하지 않았습니다(팀 공통 설정에 `eval_strategy` 없음). 그래서 학습 직후에는 "1 epoch 끝 = 최종 어댑터"라는 규칙만 있었고, 체크포인트 가운데 무엇이 가장 나은지 고른 기록이 없었습니다. 학습 loss만으로 고르면 학습 데이터에 맞춘 정도만 보게 되므로, 학습에 쓰지 않은 개발 문항으로 다시 계산했습니다.

### 방법

| 항목 | 값 |
| --- | --- |
| 데이터 | `dev.jsonl` 39문항 (답변 토큰 2,853개) |
| 형식 | 학습과 같음: 팀 지시문, `enable_thinking=False`, 빈 think 블록 뒤 답변 토큰만 loss 계산 |
| 지표 | 답변 토큰 평균 cross-entropy (토큰 가중). 문항별 평균의 평균도 함께 |
| 대상 | 기본 모델(어댑터 없음), checkpoint-27, 54, 81, 105 |
| 모델 로드 | `unsloth/Qwen3-14B`@b8755c0b, 8bit (bitsandbytes) + PEFT 어댑터 |
| 코드 | 레포 `training/eval_ckpt_dev_loss_lora8bit.py` |
| 실행 | 2026-12-08 Colab L4, 5.3분 |
| 선택 기준 | dev loss(토큰 가중)가 가장 낮은 체크포인트 |

### 결과

| 체크포인트 | epoch | dev loss (토큰 가중) | dev loss (문항 평균) | 직전 구간 학습 loss | 어댑터 SHA256 (앞 16자) |
| --- | --- | --- | --- | --- | --- |
| 기본 모델 | 0 | 0.7215 | 0.7290 | — | — |
| checkpoint-27 | 0.25 | 0.2640 | 0.2400 | 0.402 | `7bf800905756dd58` |
| checkpoint-54 | 0.5 | 0.2603 | 0.2356 | 0.301 | `7d217daaf5cc27d5` |
| checkpoint-81 | 0.75 | 0.2531 | 0.2298 | 0.311 | `ec0bb2f3bb8c7c90` |
| **checkpoint-105** | **1.0** | **0.2519** | **0.2280** | 0.283 | `8f52b89f7363b9de` |

### 선택

- **선택: checkpoint-105.** 두 지표 모두 가장 낮습니다.
- checkpoint-105의 어댑터 파일은 최종 어댑터 `adapter_lora8bit`와 SHA256이 같습니다. 그래서 팀 규칙(1 epoch 끝)과 dev loss 기준의 선택이 일치합니다.
- dev loss는 체크포인트마다 꾸준히 내려가고 다시 오르지 않았습니다. 1 epoch 안에서는 과적합 징후가 보이지 않습니다.
- 기본 모델 대비 dev loss는 0.7215 → 0.2519로 약 65% 줄었습니다. 대부분은 첫 0.25 epoch에서 줄었고(0.264), 이후 개선은 0.012로 작습니다.
- 참고로 학습 loss가 가장 낮은 스텝은 74(0.1448)이지만, 그 스텝에는 체크포인트가 없고 한 스텝 값이라 선택 근거로 쓰지 않았습니다.

## 토크나이저 파일 검증 (2026-12-08)

### 왜 확인했나

HF 제출 전에 비교해 보니, 학습 후 저장한 `adapter_lora8bit/tokenizer.json`의 SHA256이 팀 기준 파일과 달랐습니다. 팀 서빙 스크립트(`aicampusLLM/team04` main의 `serve_team.py`)는 `tokenizer.json`의 SHA256이 `aeb13307…`인지 검사하고, 다르면 서빙을 시작하지 않습니다. 그래서 실험 설정이 달랐던 것인지, 저장 형식만 다른 것인지 확인했습니다.

### 파일 해시

| 파일 | 크기(바이트) | SHA256 |
| --- | --- | --- |
| 팀 기준 `unsloth/Qwen3-14B-unsloth-bnb-4bit` @ `46105e24` | 11,422,654 | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |
| 학습에 쓴 원본 `unsloth/Qwen3-14B` @ `b8755c0b` | 11,422,654 | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` (같음) |
| 학습 후 저장본 `adapter_lora8bit/tokenizer.json` | 11,422,650 | `be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506` |
| 참고: 팀원 브랜치 `qlora-lys-r16-step105` | 11,422,924 | `476870a1f2fb6f6a2759a6ede2383bf9d5d738f17844563b65c91965b722ae09` |
| 참고: 튜터 브랜치 `tutor-dora-ojh-4b614a9` | 11,422,654 | `aeb13307…` (팀 기준과 같음) |

학습은 팀 기준과 같은 파일로 시작했습니다. 차이는 학습이 끝난 뒤 `save_pretrained`가 파일을 다시 쓰면서 생겼습니다.

### JSON 항목 비교 (저장본 vs 팀 기준)

| 항목 | 결과 |
| --- | --- |
| `model` (어휘 151,669개, 병합 규칙) | 같음 |
| `added_tokens` (특수 토큰) | 같음 |
| `normalizer`, `post_processor` | 같음 |
| `pre_tokenizer` 분리 정규식 | 같음 |
| `pre_tokenizer` ByteLevel `trim_offsets` | false → true |
| `decoder` ByteLevel `add_prefix_space`, `trim_offsets`, `use_regex` | false → true |

달라진 값은 우리가 설정한 파라미터가 아닙니다. 학습 스크립트는 토크나이저 옵션을 지정하지 않으며, transformers 5.17이 저장할 때 ByteLevel 기본값을 써넣은 것입니다. 참고 브랜치 `qlora-lys-r16-step105`도 같은 세 값이 다르고, `post_processor`까지 `TemplateProcessing`으로 바뀌어 있습니다.

### 토큰화 결과 비교 (train 833 + dev 39 + final_eval 33 = 905개)

| 비교 | 다른 개수 |
| --- | --- |
| 토큰 ID (JSON 원문 전체) | 0 / 905 |
| 토큰 ID (프롬프트 + `<\|im_start\|>assistant` 답변 구간) | 0 / 905 |
| 글자 위치 offset (dev loss 마스킹에 쓴 값) | 0 / 905 |
| 디코딩 결과 | 0 / 905 |

### 결론

- 실험 일관성은 유지됩니다. 학습은 팀 기준과 바이트까지 같은 토크나이저로 했습니다.
- dev loss 평가는 저장본을 썼지만, 토큰 ID와 offset이 원본과 같아서 결과도 같습니다.
- HF 제출에는 팀 기준 원본(`aeb13307…`)과 원본 `tokenizer_config.json`을 올립니다. 내용이 같으니 모델 동작은 바뀌지 않고, `serve_team.py`의 해시 검사도 통과합니다.
- 채팅 템플릿 저장본 `chat_template.jinja`(SHA256 `96fd16d3…`)는 `serve_team.py`가 검사하는 값과 같아서 그대로 올립니다.

## 평가 현황

| 항목 | 상태 |
| --- | --- |
| 학습 직후 답변 1건 (dev 첫 문항, greedy 256토큰) | 통과. 정답과 같은 내용("가정의례에 관한 학식과 경험이 풍부한 사람")으로 답함 (`restore_record_after_training.json`) |
| 체크포인트별 dev loss | 완료 (위 표) |
| 개발 문항 39개 답변 생성 | 아직 안 함. `evaluation/eval_generate_dev.py`를 8bit용으로 바꿔야 함 |
| 기본 모델과 답변 비교 | 아직 안 함 (`gen_dev_base.jsonl`과 비교 예정) |

## 주의할 점

- loss가 내려간 것은 정답 문장을 잘 따라 쓰게 되었다는 뜻이며, 정확도가 올랐다는 근거가 아닙니다. 정확도는 답변 생성과 판정으로 확인합니다.
- 개발 문항이 39개라 체크포인트 사이 dev loss 차이(0.001~0.007)는 우연일 수 있습니다. 선택 결과가 팀 규칙과 같아서 결론에는 영향이 없습니다.
- 기본 모델이 팀 기준(4bit 저장소)과 다릅니다. Colab 평가는 `unsloth/Qwen3-14B`@b8755c0b를 8bit로 올려 이 어댑터를 붙입니다. 반면 팀 서빙 스크립트 `serve_team.py`는 4bit 기본 모델(`46105e24`)에 어댑터를 붙이므로, 서빙 답변과 Colab 답변을 비교해 차이를 확인해야 합니다.
- dev loss는 Unsloth 없이 transformers + PEFT로 계산했습니다. 학습 때와 같은 8bit 가중치·형식이지만 커널이 달라 소수점 셋째 자리 정도의 차이는 있을 수 있습니다.
- W&B 기록이 없습니다. 스텝별 곡선은 이 문서의 표와 `lora8bit_loss_history.json`으로 대신합니다.

## Hugging Face 제출 기록 (2026-12-08)

| 항목 | 값 |
| --- | --- |
| 저장소 | `aicampusLLM/team04` (비공개 확인) |
| 브랜치 | `lora8bit-chj-r16-step105` (`main`에서 분기, 팀원 브랜치 `qlora-lys-r16-step105` 형식) |
| 커밋 SHA | `e677aebd35a6fac9b1028a273f81b3a35fdbe514` |
| ADAPTER_SHA256 | `8f52b89f7363b9deaf226db4c73bb1d579d6cab88423f67cdef8ad4c8c0b90de` (업로드 후 원격 LFS 해시로 확인) |
| tokenizer.json | 팀 기준 원본 `aeb13307…` (원격 LFS 해시로 확인) |
| chat_template.jinja | `96fd16d3…` (`serve_team.py` 검사값과 같음) |
| adapter_config.json | `target_modules`를 같은 7개 모듈 목록으로 정리 (Unsloth 정규식 문자열 대신) |
| 함께 올린 기록 | `records/train_summary.json`, `records/restore_record_after_training.json`, `records/dev_loss_by_checkpoint.json` |
| `main`에서 따라온 파일 | `serve_team.py`, `.gitattributes` |

## 남은 일

1. 개발 문항 39개 답변 생성과 기본 모델 비교
2. 팀 서빙(4bit 기본 모델 + 이 어댑터) 답변과 Colab(8bit) 답변 비교
3. W&B 연동 (API 키 받은 뒤)

## 파일 위치

| 내용 | 위치 |
| --- | --- |
| 어댑터 (1 epoch, 선택) | Drive `project4_lora8bit_1ep/adapter_lora8bit` |
| 체크포인트 | Drive `project4_lora8bit_1ep/ckpt/checkpoint-27, 54, 81, 105` |
| 학습 기록 | Drive `project4_lora8bit_1ep/train_summary.json`, `train.log` |
| 학습 직후 답변 | Drive `project4_lora8bit_1ep/restore_record_after_training.json` |
| 체크포인트별 dev loss | Drive `project4_lora8bit_1ep/dev_loss_by_checkpoint.json`, `dev_loss.log` / 레포 `training/dev_loss_by_checkpoint_lora8bit.json` |
| 스텝별 학습 loss | 레포 `training/lora8bit_loss_history.json` |
| 학습 코드 | 레포 `training/train_lora8bit.py` |
| dev loss 코드 | 레포 `training/eval_ckpt_dev_loss_lora8bit.py` |
| 실행 기록 | 레포 `training/lora8bit_run_log.md` |
| 실행 절차·결과 노트북 | 레포 `training/train_lora8bit.ipynb` |
| 학습 요약 사본 | 레포 `training/lora8bit_train_summary.json` (Drive 원본과 SHA256 같음) |
| 학습 직후 답변 사본 | 레포 `training/lora8bit_restore_record.json` (Drive 원본과 SHA256 같음) |
| loss 곡선 | 레포 `training/images/lora8bit_loss.png` |
| 제출본 | HF `aicampusLLM/team04` 브랜치 `lora8bit-chj-r16-step105` @ `e677aebd` |
