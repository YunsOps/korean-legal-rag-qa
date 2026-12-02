# 파인튜닝 환경 맞추기 (4차 프로젝트 · 후보 4종 공통)

작성일 2026-12-02 · 작성 오주헌 (후보 D. DoRA 기준)

## 한 줄 요약

후보 4종(A. QLoRA, B. 8bit LoRA, C. rsLoRA, D. DoRA)을 공정하게 비교하려면 후보 방식만 다르고 나머지는 모두 같아야 합니다.
## 1. 반드시 똑같이 맞출 것

| 구분 | 맞출 값 |
| --- | --- |
| 데이터 | 공유한 `train.jsonl`(833문항 / 84문서), `dev.jsonl`(39 / 11), `final_eval.jsonl`(33 / 6)을 그대로 사용. 분할 기준은 문서 단위 |
| 기본 모델 | `unsloth/Qwen3-14B-unsloth-bnb-4bit` |
| revision | `46105e245750aad3be7fd1d81c21cb03a0e438ed` (`serve_team.py`와 동일) |
| 채팅 형식 | `enable_thinking=False`, 답변 끝에 `<\|im_end\|>` |
| 손실 계산 | 답변 부분에만 loss 계산 (`train_on_responses_only`) |
| 지시문 | `다음 지문만 근거로 질문에 답하세요.` + `[지문]` + `[질문]` 형식 (스크립트의 `INSTR`) |
| 시드 | 3407 |
| max_length | 2048 (서빙 한도와 동일) |
| 배치 | 1 × 기울기 누적 8 = 유효 배치 8 (1 epoch = 105스텝) |
| 학습량 | 1 epoch 학습, 27스텝(0.25 epoch)마다 저장 (튜터 안내) |
| 학습률 | 2e-4, warmup 3스텝, 선형 감소 |
| 옵티마이저 | adamw_8bit, bf16 |
| 어댑터 | r=16, alpha=16, dropout 0, 레이어 40개 × 7곳 (q, k, v, o, gate, up, down) |
| 개발 문항 평가 | greedy(샘플링 없음), `max_new_tokens` 256, 같은 `dev.jsonl`, 같은 `eval_generate_dev.py` |

### 후보별로 다른 것

| 후보 | 다른 점 |
| --- | --- |
| A. QLoRA | 기본 모델을 4bit로 올림 |
| B. 8bit LoRA | 기본 모델을 8bit로 올림 |
| C. rsLoRA | 스케일을 α/√r로 계산 (`use_rslora=True`) |
| D. DoRA | 가중치를 크기와 방향으로 나눠 학습 (`use_dora=True`) |

## 2. 실행 환경

| 항목 | 값 |
| --- | --- |
| GPU | Colab L4 (사용 가능 22GiB) |
| Unsloth / Transformers | 2026.11.13 / 5.17.0 |
| PyTorch | 2.14.1+cu130 |

- 실행마다 새 세션에서 시작하고, 첫 줄에서 `import unsloth`를 먼저 합니다.
- 데이터 준비 셀(4단계)은 다시 돌리지 않습니다. 공유 파일을 덮어씁니다.
- 학습하는 쪽과 평가하는 쪽이 같은 데이터를 쓰는지 settings JSON의 `data_sha256`으로 대조합니다.
- 기본 모델의 토크나이저와 채팅 템플릿은 서빙 쪽과 같은 파일이어야 합니다 (`serve_team.py` 기준으로 해시 일치 확인 완료).

## 3. 기록과 보관 방식

| 항목 | 규칙 |
| --- | --- |
| Wandb | 프로젝트 `korean-legal-rag-qa`, run 이름은 `후보-r16-sft-1ep` 형식 (예: `dora-r16-sft-1ep`) |
| Wandb 키 | Colab Secrets `WANDB_API_KEY`로만 넣기 |
| Drive 폴더 | 후보마다 하나씩 (예: `project4_dora_1ep`) |
| 폴더 안 파일 | `ckpt/`, `adapter_*`, `train_summary.json`, `restore_record_after_training.json` (학습 직후 답변) |
| 개발 문항 답변 | `gen_dev_<이름표>.jsonl`과 `_settings.json` |
| 보안 | 토큰과 개인정보는 코드, 로그, 슬라이드, README에 넣지 않음. Hugging Face 저장소는 비공개 |
| 제출 | 어댑터, 지정 토크나이저와 채팅 템플릿, 40자 커밋 SHA, 학습 기록 |

## 4. 실행 순서 (후보 공통)

1. 새 Colab 세션에서 학습 셀 실행 (1 epoch, 체크포인트 27/54/81/105)
2. 학습 직후 답변 기록 확인 (`restore_record_after_training.json`)
3. Drive 폴더 백업
4. 새 Colab 세션에서 개발 문항 평가 셀 실행 (`eval_generate_dev.py`)
5. 기본 모델 결과(`gen_dev_base.jsonl`)와 같은 판정 기준으로 비교
