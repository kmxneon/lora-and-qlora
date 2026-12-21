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
* **해석 주의:** int8 양자화 단독 베이스라인이 없어 양자화 자체의 영향인지 학습 과정의 영향인지 구분할 수 없으며, KerasHub `quantize("int8")` 방식으로 QLoRA 논문(4-bit NF4)과 다릅니다.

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
* int8-only 비교군 추가 및 LoRA/QLoRA 별도 하이퍼파라미터·다중 seed 검증 필요
