# Architecture

PyTorch 기반 BPE 기반 GPT 학습/생성 시스템.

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
    │      │
    │      ▼
    │  torch.load ◄── best.pt ──► torch.save
    │
    └──► SummaryWriter ──► outputs/tensorboard/
```

### 의존성 방향

| 모듈 | 의존 | 용도 |
|------|------|------|
| `tokenizer.py` | tokenizers | BPE encode/decode |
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
Tokenizer.encode()             BPE → 정수 ID 리스트
    │
    ▼
TextDataset                     (input[t], target[t+1]) 쌍 생성
    │
    ▼
DataLoader                      배치 단위로 묶음
    │
    ▼
torch.load() ← best.pt         체크포인트 로드 (resume)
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
load_checkpoint()               GPT + Tokenizer 복원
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
| `Tokenizer` | tokenizer.py | BPE 기반 encode(string→IDs) / decode(IDs→string) |
| `TextDataset` | dataset.py | 토큰 리스트를 (input, target) 시퀀스 쌍으로 변환 |
| `GPT` | model.py | Decoder-only Transformer, 전체 모델 |
| `TransformerBlock` | model.py | LayerNorm → Attention → LayerNorm → FFN |
| `MultiHeadAttention` | model.py | Masked scaled dot-product self-attention |
| `FeedForward` | model.py | Linear(4×) → GELU → Linear(÷4) |
| `Trainer` | trainer.py | 학습 루프: loss 계산, backward, optimizer, 평가, 체크포인트 저장/로드, TensorBoard 로깅 |

## Configuration

`config/default.yaml` — 세 가지 섹션으로 구성:

### model

| Field | Default | Description |
|-------|---------|-------------|
| `vocab_size` | 4096 | BPE 최대 어휘 크기 (데이터에 따라 실제 크기는 자동 결정) |
| `n_embd` | 256 | 임베딩 차원 |
| `n_head` | 4 | 어텐션 헤드 수 |
| `n_layer` | 6 | Transformer block 수 |
| `block_size` | 256 | 최대 컨텍스트 길이 (BPE 토큰 기준) |
| `dropout` | 0.1 | 드롭아웃 비율 |

### training

| Field | Default | Description |
|-------|---------|-------------|
| `batch_size` | 64 | 배치 크기 |
| `learning_rate` | 0.001 | AdamW 학습률 |
| `max_iters` | 10000 | 총 학습 스텝 수 |
| `eval_interval` | 1000 | 평가 및 체크포인트 저장 주기 |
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
| `optimizer_state_dict` | dict | AdamW 옵티마이저 상태 (모멘텀, 적응형 학습률) |
| `tokenizer` | str | BPE tokenizer JSON 직렬화 문자열 |
| `step` | int | 저장 시점의 스텝 |
| `val_loss` | float | 저장 시점의 validation loss |

### TensorBoard 로그 (`outputs/tensorboard/`)

TensorBoard event 파일이 저장됩니다. 실시간으로 loss, perplexity, gradient norm을 그래프로 확인할 수 있습니다.

```bash
tensorboard --logdir outputs/tensorboard
```

## Files

```
src/minigpt/
├── config.py               YAML → Config dataclass
├── tokenizer.py            BPE encode/decode
├── dataset.py              TextDataset + create_dataloader
├── model.py                GPT (Attention, FFN, TransformerBlock)
├── trainer.py              학습 루프 (AdamW, 평가, 체크포인트, resume, TensorBoard 로깅)
└── generate.py             체크포인트 로드 + 텍스트 생성

tests/
├── test_tokenizer.py       6 tests
└── test_model.py           4 tests
```
