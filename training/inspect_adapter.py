import json, re, collections
from google.colab import drive
drive.mount('/content/drive')
OUT = "/content/drive/MyDrive/project4_dora"
from safetensors import safe_open

# 1) loss
s = json.load(open(f"{OUT}/train_summary.json", encoding="utf-8"))
h = s["loss_history"]
best = min(range(len(h)), key=lambda i: h[i])
print("[loss]")
print(f"  처음 {h[0]:.4f} → 마지막 {h[-1]:.4f} | 최저 {h[best]:.4f} (step {best + 1}) | 마지막 5스텝 평균 {sum(h[-5:]) / 5:.4f}")

# 2) 어댑터 설정과 위치
cfg = json.load(open(f"{OUT}/adapter_dora/adapter_config.json"))
print("\n[어댑터 설정]")
print(f"  r={cfg['r']} alpha={cfg['lora_alpha']} use_dora={cfg.get('use_dora')} dropout={cfg.get('lora_dropout')}")
print("  붙은 위치(target_modules):", cfg["target_modules"])

# 3) 파일 안의 실제 가중치를 위치별로 집계 (텐서를 읽지 않고 모양만 확인)
cnt, par = collections.Counter(), collections.Counter()
layers, total = set(), 0
with safe_open(f"{OUT}/adapter_dora/adapter_model.safetensors", "np") as f:
    for k in f.keys():
        shape = f.get_slice(k).get_shape()
        n = 1
        for d in shape: n *= d
        total += n
        m = re.search(r"layers\.(\d+)\..*?(\w+_proj)\.(lora_A|lora_B|lora_magnitude_vector)", k)
        if m:
            layers.add(int(m.group(1)))
            cnt[(m.group(2), m.group(3))] += 1
            par[m.group(2)] += n
print(f"\n[어댑터 위치별 파라미터] 레이어 {len(layers)}개")
names = {"q_proj": "query", "k_proj": "key", "v_proj": "value", "o_proj": "attention 출력",
         "gate_proj": "MLP gate", "up_proj": "MLP up", "down_proj": "MLP down"}
for p in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]:
    if par[p]:
        print(f"  {p:10s} ({names[p]:10s}) {par[p]:>12,}개")
mag = sum(v for (p, t), v in cnt.items() if t == "lora_magnitude_vector")
print(f"  DoRA 크기 벡터(magnitude) 텐서 {mag}개")
print(f"\n[가중치] 학습한 가중치(어댑터) 합계 {total:,}개 (기대값 66,314,240)")
print("  전체 가중치: 기본 모델 약 14.8B(Qwen3-14B 모델 카드 기준, 고정) + 어댑터 66.3M → 학습 비율 약 0.45%")
print("\n[VRAM] 사용 가능 22.0GiB (L4). 환경 시험(6스텝) DoRA 최대 allocated 16.6GiB / reserved 16.9GiB")
