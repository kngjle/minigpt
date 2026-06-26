# Architecture

PyTorch 기반 character-level GPT 학습/생성 시스템.

## Module Dependency

```
config/default.yaml
        │
        ▼
    config.py ◄────────────────────────────┐
        │                                  │
        ▼                                  │
   ┌─ trainer.py ────► model.py ◄─────── generate.py
   │      │                ▲                  │
   │      ▼                │                  │
   │  dataset.py       tokenizer.py ◄─────────┘
   │      │
   │      ▼
   │  TextDataset
   │      │
   │      ▼
   │  DataLoader
   │
   └─────► outputs/checkpoints/best.pt
```

### 의존성 방향

| 모듈 | 의존 | 용도 |
|------|------|------|
| `tokenizer.py` | (없음) | 독립적, 문자 ↔ ID 변환 |
| `dataset.py` | (없음) | 독립적, 텍스트 → 학습 쌍 |
| `config.py` | PyYAML | `default.yaml` → Config dataclass |
| `model.py` | tokenizer | generate()에서 encode/decode |
| `trainer.py` | config, dataset, model, tokenizer | 학습 orchestration |
| `generate.py` | model, tokenizer, config | 체크포인트 로드 → 생성 |

## Data Flow

### Training Pipeline

```
data/sample.txt
    │
    ▼
Tokenizer.encode()              문자 → 정수 ID 리스트
    │
    ▼
TextDataset                     (input[t], target[t+1]) 쌍 생성
    │
    ▼
DataLoader                      배치 단위로 묶음
    │
    ▼
GPT.forward(x, targets)         logits + cross-entropy loss
    │
    ▼
loss.backward()                 그래디언트 계산
    │
    ▼
optimizer.step()                AdamW 파라미터 업데이트
    │
    ▼ (eval_interval 마다)
estimate_loss()                 train/val loss 평가
    │
    ▼
torch.save() → best.pt          체크포인트 저장
```

### Generation Pipeline

```
outputs/checkpoints/best.pt
    │
    ▼
load_checkpoint()               GPT + Tokenizer + Config 복원
    │
    ▼
GPT.generate(idx, max_new, temp, top_k)
    │  ├─ temperature scaling
    │  ├─ top-k 필터링
    │  └─ multinomial sampling (autoregressive)
    │
    ▼
Tokenizer.decode()              정수 ID → 문자열
    │
    ▼
생성된 텍스트
```

## Key Classes

| Class | File | Role |
|-------|------|------|
| `Config` | config.py | YAML → dataclass 변환, model/training/generate 설정 보관 |
| `Tokenizer` | tokenizer.py | 문자 기반 encode(string→IDs) / decode(IDs→string) |
| `TextDataset` | dataset.py | 토큰 리스트를 (input, target) 시퀀스 쌍으로 변환 |
| `GPT` | model.py | Decoder-only Transformer, 전체 모델 |
| `TransformerBlock` | model.py | LayerNorm → Attention → LayerNorm → FFN |
| `MultiHeadAttention` | model.py | Masked scaled dot-product self-attention |
| `FeedForward` | model.py | Linear(4×) → GELU → Linear(÷4) |
| `Trainer` | trainer.py | 학습 루프: loss 계산, backward, optimizer, 평가, 체크포인트 |

## Configuration

`config/default.yaml` — 세 가지 섹션으로 구성:

### model

| Field | Default | Description |
|-------|---------|-------------|
| `vocab_size` | 128 | 단어 집합 크기 (데이터에 따라 실제 사용된 크기로 오버라이드) |
| `n_embd` | 256 | 임베딩 차원 |
| `n_head` | 4 | 어텐션 헤드 수 |
| `n_layer` | 6 | Transformer block 수 |
| `block_size` | 128 | 최대 컨텍스트 길이 |
| `dropout` | 0.1 | 드롭아웃 비율 |

### training

| Field | Default | Description |
|-------|---------|-------------|
| `batch_size` | 64 | 배치 크기 |
| `learning_rate` | 0.001 | AdamW 학습률 |
| `max_iters` | 5000 | 총 학습 스텝 수 |
| `eval_interval` | 500 | 평가 및 체크포인트 저장 주기 |
| `eval_iters` | 200 | 평가 시 사용할 배치 수 |
| `warmup_iters` | 100 | 웜업 스텝 수 (현재 미사용) |

### generate

| Field | Default | Description |
|-------|---------|-------------|
| `temperature` | 0.8 | 샘플링 온도 (낮을수록 deterministic) |
| `top_k` | 40 | top-k 필터링 (상위 k개만 샘플링) |
| `max_new_tokens` | 500 | 최대 생성 토큰 수 |

## Outputs

### 체크포인트 (`outputs/checkpoints/best.pt`)

| Key | Type | Description |
|-----|------|-------------|
| `model_state_dict` | dict | GPT 모델 가중치 |
| `tokenizer_stoi` | dict | 문자→ID 매핑 |
| `tokenizer_itos` | dict | ID→문자 매핑 |
| `config` | Config | 학습에 사용된 설정 |
| `step` | int | 저장 시점의 스텝 |
| `val_loss` | float | 저장 시점의 validation loss |

## Files

```
src/llm/
├── config.py        185 B      YAML → Config dataclass
├── tokenizer.py     494 B      Character-level encode/decode
├── dataset.py       618 B      TextDataset + create_dataloader
├── model.py         4.0 KB     GPT (Attention, FFN, TransformerBlock)
├── trainer.py       3.6 KB     학습 루프 (AdamW, 평가, 체크포인트)
└── generate.py      2.0 KB     체크포인트 로드 + 텍스트 생성

tests/
├── test_tokenizer.py     698 B    5 tests
└── test_model.py         862 B    4 tests
```
