# 후보 B. 8bit LoRA 실행 기록

## 다음 업무 (이번 작업 이후)
- W&B API 키를 받으면 W&B 기록을 다시 켜기: 스크립트에 W&B 설정 복원 (`report_to="wandb"`, run 이름 `lora8bit-r16-sft-1ep`, 프로젝트 `korean-legal-rag-qa`, 팀 조직 초대 시 `entity` 지정). 키는 Colab Secrets `WANDB_API_KEY`로만 넣기
- 기존 계정은 비활성화 상태 → support@wandb.com에 복구 요청 또는 이메일로 새 계정 생성

작성 2026-12-07 · Colab Pro L4

| # | 단계 | 결과 |
| --- | --- | --- |
| 2 | 스크립트 업로드 | `/content/train_lora8bit.py` (sha256 앞 16자 `c2f8f87b8e91847b`, 로컬과 일치). W&B 없이 `report_to="none"` |
| 3 | 패키지 설치 | unsloth 2026.11.13 · transformers 5.17.0 · torch 2.14.1+cu130 · trl 1.15.0 · peft 0.22.0 · bitsandbytes 0.50.2 |
| 4 | SMOKE 1차 | Drive 연결, `unsloth/Qwen3-14B`@b8755c0b 다운로드·8bit 로딩·어댑터 부착 통과. **채팅 템플릿 불일치로 중단** (어휘는 일치) |
| 5 | 원인 확인 | 원본 템플릿 4,761자 vs 팀 기준 4,673자. 차이는 `message.content`가 None일 때 `''`로 바꾸는 3줄뿐 (문자열 내용에는 영향 없음) |
| 6 | 스크립트 수정 | 팀 기준 템플릿으로 교체 + 학습 문항 전체 렌더링 동일 여부 검증 추가 + `train_summary.json`에 `chat_template_replaced_with_ref` 기록. 새 sha256 앞 16자 `4114477a106d95db` |
| 7 | 실행 방식 변경 | 브라우저가 가려지면 출력이 안 보여서 백그라운드 실행 + Drive 로그(`project4_lora8bit_1ep/smoke.log`)로 전환. `LORA8_SMOKE` 환경변수로 점검/본 학습 선택. sha256 앞 16자 `5b6bbb242ab20aee` |
| 8 | SMOKE 2차 | 8bit 로딩·토크나이저 일치·템플릿 교체 통과. **`MyDrive/project4_data/train.jsonl` 없음으로 중단** — 이 계정 Drive에 공유 데이터 폴더(바로가기)가 없음 |
| 9 | 데이터 연결 | 공유 폴더 `project4_data`를 내 드라이브에 바로가기 추가. train 833 / dev 39 / final_eval 33줄. sha256 앞 16자 train `03d5a0c6c0297e3d` · dev `409cc87296b4f49b` · final_eval `ee12a86179e8051b` |
| 10 | SMOKE 3차 | 학습 3스텝 성공 (loss 1.106→1.088, 약 30초/스텝). 사전 점검: 템플릿 렌더링 동일, `<\|im_end\|>` 누락 0, 정답 불일치 0. `train_summary.json` 저장 시 양자화 설정의 함수 값 때문에 오류 → 수정 (sha256 `2302da442616ad2c`) |
| 11 | SMOKE 4차 | exit 0. 학습 파라미터 64,225,280 (0.43%), 요약 저장·어댑터 해시·학습 직후 답변 생성 통과 |
| 12 | 본 학습 시작 | 23:04:27 (Colab 시각) 백그라운드 시작, 로그 `project4_lora8bit_1ep/train.log` |
| 1 | 환경 확인 | GPU NVIDIA L4 23,034MiB · torch 2.14.1+cu130(팀과 같음) · transformers 5.24.0(팀 5.17.0과 다름) · unsloth 미설치 |
| 13 | 본 학습 완료 | 23:52 exit 0. 105 step · 44.4분 · 최대 VRAM 18.56GiB(할당)/18.7GiB(예약). 구간 평균 loss 1–27 0.402 · 28–54 0.301 · 55–81 0.311 · 82–105 0.283 (first 0.922 → last 0.201). DoRA 참고 0.381/0.302/0.313/0.285, 82.6분 |
| 14 | 저장 확인 | `adapter_lora8bit` · `ADAPTER_SHA256=8f52b89f7363b9deaf226db4c73bb1d579d6cab88423f67cdef8ad4c8c0b90de` · `train_summary.json` · `restore_record_after_training.json` · ckpt 27/54/81/105 (모두 `MyDrive/project4_lora8bit_1ep`) |

## 남은 작업 (사용자 지시로 저장까지만 진행, 이후 재개)
- dev 평가: `evaluation/eval_generate_dev.py`를 8bit용으로 수정 (base `unsloth/Qwen3-14B`@b8755c0b + `load_in_8bit` + PeftModel) 후 `gen_dev_base.jsonl`과 비교
- Hugging Face 비공개 저장소 제출
- W&B 연동 (위 "다음 업무")

## 2026-12-08 보고서 작성
| # | 단계 | 결과 |
| --- | --- | --- |
| 15 | 기록 점검 | 스텝별 loss는 `train_summary.json`에 있음(105개). 최적 체크포인트 선택 기록은 없었음(학습 중 dev 평가 없음) |
| 16 | 런타임 재준비 | 밤사이 런타임 초기화 → 같은 버전 재설치, Drive 재연결 |
| 17 | 체크포인트별 dev loss | 기본 0.7215 · ck27 0.2640 · ck54 0.2603 · ck81 0.2531 · ck105 0.2519 → checkpoint-105 선택 (최종 어댑터와 SHA256 동일) |
| 18 | 보고서 | `lora8bit-result.md` 작성 |

## 2026-12-08 HF 제출 준비
| # | 단계 | 결과 |
| --- | --- | --- |
| 19 | 런타임 재연결 | L4 배정이 지연되어 대기 후 재연결. Drive 재연결(사용자 승인) |
| 20 | 저장소·참고 브랜치 확인 | `aicampusLLM/team04` 비공개. 토큰 권한 `repo.write`. 브랜치 main · `qlora-lys-r16-step105` · `tutor-dora-ojh-4b614a9`. 참고 브랜치는 main에서 분기, 최상위에 어댑터·`adapter_config.json`·토크나이저 2개·`chat_template.jinja`·README |
| 21 | 서빙 검사 항목 | main `serve_team.py`가 4bit 기본 모델(`46105e24`)에 어댑터를 붙이고, `adapter_model.safetensors`(`ADAPTER_SHA256`)·`tokenizer.json`(`aeb13307…`)·`chat_template.jinja`(`96fd16d3…`)의 SHA256을 검사 |
| 22 | 제출 파일 대조 | 어댑터 `8f52b89f…` = ck105 · 템플릿 일치 · `tokenizer.json` 불일치(`be756060…`) · `adapter_config.json`의 `target_modules`가 정규식 문자열 |
| 23 | 토크나이저 검증 | 학습 원본 = 팀 기준(`aeb13307…`). 저장본은 ByteLevel 옵션 3개만 다름(transformers 저장 기본값). 905개 문항에서 토큰 ID·offset·디코딩 차이 0 → 실험 일관성 유지, 제출은 팀 기준 원본 사용. 보고서에 "토크나이저 파일 검증" 추가 |
| 24 | 업로드 명령 정리 | 준비/커밋/확인 셀 3개 작성. 브랜치 이름 `lora8bit-chj-r16-step105`로 확정 |
| 25 | HF 업로드 | 사용자 지시로 실행. 준비 폴더 해시 확인(어댑터 `8f52b89f…`, 토크나이저 `aeb13307…`, 템플릿 `96fd16d3…`) → 브랜치 생성·업로드 → 커밋 `e677aebd35a6fac9b1028a273f81b3a35fdbe514`. 원격 파일 12개·LFS 해시·비공개 여부 확인 |
| 26 | GitHub 정리 | Colab 작업 노트북은 디버깅 셀과 개인정보 출력이 섞여 있어 그대로 올리지 않음. 실행 절차와 결과를 정리한 `train_lora8bit.ipynb`(결과 셀은 레포 기록 파일로 로컬 실행), 기록 사본 2개, loss 곡선 추가 |
