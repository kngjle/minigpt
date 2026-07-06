# minigpt

A small GPT (decoder-only Transformer) implementation from scratch with PyTorch for educational purposes.

## Directory Structure

```
minigpt/
├── config/
│   └── default.yaml          # 하이퍼파라미터 (YAML)
├── data/
│   └── sample.txt            # 학습용 텍스트 데이터
├── scripts/
│   ├── train.sh              # 학습 실행
│   └── generate.sh           # 텍스트 생성 실행
├── src/
│   └── minigpt/
│       ├── config.py         # YAML → Config dataclass 로드
│       ├── tokenizer.py      # BPE encode/decode
│       ├── dataset.py        # TextDataset + DataLoader
│       ├── model.py          # GPT (MultiHeadAttention, FeedForward, TransformerBlock)
│       ├── trainer.py        # 학습 루프 (AdamW, TensorBoard 로깅, 체크포인트 저장/로드)
│       └── generate.py       # 텍스트 생성 (temperature, top-k sampling)
├── tests/
│   ├── test_tokenizer.py     # 토크나이저 단위 테스트
│   └── test_model.py         # 모델 단위 테스트
├── outputs/
│   ├── checkpoints/          # 학습 체크포인트 (저장/자동 재개)
│   └── tensorboard/          # TensorBoard 이벤트 파일 (학습 시각화)
├── pyproject.toml
├── .python-version
└── .gitignore
```

## Quick Start

```bash
# 학습 (best.pt 있으면 자동 재개)
bash scripts/train.sh

# 생성 (학습 완료 후)
bash scripts/generate.sh
```

## Configuration

`config/default.yaml` 파일에서 모델 구조, 학습, 생성 관련 하이퍼파라미터를 설정합니다.

```yaml
model:
  vocab_size: 4096
  n_embd: 256
  n_head: 4
  n_layer: 6
  block_size: 256
  dropout: 0.1

training:
  batch_size: 64
  learning_rate: 0.001
  max_iters: 10000
  eval_interval: 1000
  eval_iters: 200
  warmup_iters: 100

generate:
  temperature: 0.8
  top_k: 40
  max_new_tokens: 500
```

## Execution

```bash
# 설정 파일 지정
CONFIG=config/default.yaml bash scripts/train.sh

# 데이터 파일 지정
DATA=data/sample.txt bash scripts/train.sh

# 생성 시 프롬프트 지정
PROMPT="안녕하세요" bash scripts/generate.sh

# 생성 파라미터 변경
TEMP=1.0 TOP_K=50 MAX_TOKENS=200 bash scripts/generate.sh
```

## Monitoring

학습 중 메트릭을 실시간으로 확인하려면 TensorBoard를 사용합니다.

```bash
# 설치 (최초 1회)
uv add tensorboard

# 실행
uv run tensorboard --logdir outputs/tensorboard
# → http://localhost:6006
```

기록되는 메트릭:

| 항목 | 설명 |
|------|------|
| `train/loss` | 학습 loss |
| `val/loss` | 검증 loss |
| `val/perplexity` | `exp(val_loss)`, 언어 모델 성능 지표 |
| `params/grad_norm` | gradient norm, 학습 안정성 확인 |

## Testing

```bash
uv run pytest tests/ -v
```

## Architecture

전체 시스템 구조와 데이터 흐름은 [docs/architecture.md](docs/architecture.md) 를 참고하세요.

주요 설계 결정은 [Architecture Decision Records](docs/adr/index.md) 에 기록되어 있습니다.

### Overfitting

`data/sample.txt`는 코드 검증용으로 작은 데이터셋입니다. 학습 초반에 과적합되므로, 실제 학습은 충분히 큰 한국어 텍스트 데이터를 사용하세요.
