# Gemma 2B LoRA / QLoRA 파인튜닝 (French → English)

Keras(JAX)와 KerasHub를 사용해 `gemma_1.1_instruct_2b_en`을 `mtnt/fr-en`에 파인튜닝하고, Colab에서 **Base / LoRA / QLoRA(int8)** 번역 성능을 비교한 실험입니다.

## 결과

MTNT fr-en 테스트셋(1,022문장, greedy 디코딩) 기준입니다.

| 모델 | BLEU | chrF | Base 대비 (BLEU / chrF) | 빈 출력 |
| --- | --- | --- | --- | --- |
| Base | 24.20 | 47.53 | – | 0 |
| **LoRA** | **38.45** | **58.92** | **+14.25 / +11.39** | 0 |
| QLoRA (int8) | 16.69 | 41.46 | −7.51 / −6.07 | 0 |

* **LoRA**는 Base 대비 큰 폭으로 상승했으나, **QLoRA**는 Base보다 낮았습니다. (BLEU·chrF 모두 높을수록 유리하며, 유의어 표현은 낮게 평가될 수 있습니다.)
* 여기서의 QLoRA는 KerasHub `quantize("int8")` 방식입니다.

## QLoRA 성능 저하 분석

### 1. 양자화 자체의 손실

`setting_0`의 QLoRA는 LoRA B 행렬이 모두 0이어서, 사실상 **int8 양자화만 적용한 모델**입니다. 같은 테스트 문장 20개로 비교한 결과는 다음과 같습니다.

| 모델 | BLEU | chrF |
| --- | --- | --- |
| Base | 20.24 | 46.04 |
| int8 only (`setting_0`) | 17.45 | 43.10 |
| QLoRA (`setting_2`) | 17.66 | 41.95 |

양자화만으로 점수가 낮아졌고, `setting_2`의 학습이 이를 회복했다는 근거는 보이지 않습니다. 단, 표본이 20문장뿐이고 생성 최대 길이가 다릅니다(`setting_0` 128, `setting_2` 256).

### 2. 학습 설정에 따른 붕괴

| 설정 (평가 문장 수) | lr / rank / epochs | LoRA BLEU | QLoRA BLEU |
| --- | --- | --- | --- |
| `setting_1` (500) | 1e-4 / 16 / 2 | 35.10 | 4.80 |
| `setting_2` (1,022) | 5e-5 / 32 / 1 | 38.45 | 16.69 |

`setting_1`의 QLoRA 출력에서는 프랑스어 반복, `A -> B` 형태의 설명, 깨진 글자가 확인됩니다. 학습 과정이 성능을 해칠 수 있음을 시사하지만, 여러 설정(seq_len, 학습 데이터 수 포함)이 함께 달라 원인을 분리할 수는 없습니다.

### 3. `setting_2`의 양상

출력 길이는 정상 범위(참조의 1.04배)이지만 n-gram 정밀도가 낮습니다. 문장별 chrF 기준(±1점 초과 차이)으로 Base보다 나빠진 문장이 643개, 좋아진 문장이 287개이며, 원문의 의미에서 벗어난 번역이 관찰됩니다.

### 추정 원인 (미검증)

Keras의 int8 모드는 가중치와 층 입력을 양자화하고, 역전파는 복원한 가중치로 근사합니다. 이로 인한 gradient 오차가 batch size 1, AdamW 학습에서 누적됐을 가능성이 있습니다.

## 설정 및 프롬프트

* **모델/데이터:** `gemma_1.1_instruct_2b_en`, `mtnt/fr-en` (train 18,942 / test 1,022; `seq_len` 초과 샘플은 truncation 대신 제외)
* **본 실험(`setting=2`) 설정:** 학습 `seq_len` 192 / 생성 최대 256, batch size 1, 1 epoch, LoRA rank 32, AdamW (`lr=5e-5`, `weight_decay=1e-2`), sparse categorical cross-entropy, `bfloat16`, seed 42

```text
<start_of_turn>user
Translate French into English:
{source}<end_of_turn>
<start_of_turn>model
Translation:
{target}<end_of_turn>
```

## 실행 방법

1. Kaggle Gemma 약관 동의 후 `~/.kaggle/kaggle.json` 배치
2. Colab에서 `lora_and_qlora.ipynb` 실행 및 Google Drive 마운트
3. `hyper_setting` 선택:

| 값 | 용도 | seq_len | rank | epochs | optimizer (lr) | train / eval 상한 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 스모크 테스트 | 64 | 4 | 1 | SGD (1e-4) | 100 / 20 |
| 1 | 서브셋 실험 | 128 | 16 | 2 | AdamW (1e-4) | 5,000 / 500 |
| 2 | 본 실험 | 192 | 32 | 1 | AdamW (5e-5) | 18,942 / 1,022 |

4. `RUN_MODE`를 `base` → `lora` → `qlora` → `eval` 순으로 실행(모드 전환 시마다 세션 재시작 권장)

## 출력 및 개선점

저장 경로: `MyDrive/gemma_mtnt_eval/setting_{hyper_setting}/` (`base.jsonl`, `lora.jsonl`, `qlora.jsonl`, `lora_weights.lora.h5`, `qlora_weights.lora.h5`, `eval_results.csv`)

* 프롬프트 토큰까지 loss에 반영되므로 응답(`dst`) 구간 마스킹 필요
* 전체 1,022문장에 대한 int8-only 평가 필요
* QLoRA 학습률을 낮춘 실험(예: 1e-5), 학습 loss 기록, 다중 seed 검증 필요
