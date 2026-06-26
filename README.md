# LLM

A small GPT (decoder-only Transformer) implementation from scratch with PyTorch for educational purposes.

## Directory Structure

```
llm/
├── config/
│   └── default.yaml          # 하이퍼파라미터 (YAML)
├── data/
│   └── sample.txt            # 학습용 텍스트 데이터
├── scripts/
│   ├── train.sh              # 학습 실행
│   └── generate.sh           # 텍스트 생성 실행
├── src/
│   └── llm/
│       ├── config.py         # YAML → Config dataclass 로드
│       ├── tokenizer.py      # Character-level encode/decode
│       ├── dataset.py        # TextDataset + DataLoader
│       ├── model.py          # GPT (MultiHeadAttention, FeedForward, TransformerBlock)
│       ├── trainer.py        # 학습 루프 (AdamW, loss 로깅, 체크포인트 저장)
│       └── generate.py       # 텍스트 생성 (temperature, top-k sampling)
├── tests/
│   ├── test_tokenizer.py     # 토크나이저 단위 테스트
│   └── test_model.py         # 모델 단위 테스트
├── outputs/
│   └── checkpoints/          # 학습된 모델 가중치 저장
├── pyproject.toml
├── .python-version
└── .gitignore
```

## Quick Start

```bash
# 학습
bash scripts/train.sh

# 생성 (학습 완료 후)
bash scripts/generate.sh
```

## Configuration

`config/default.yaml` 파일에서 모델 구조, 학습, 생성 관련 하이퍼파라미터를 설정합니다.

```yaml
model:
  vocab_size: 128
  n_embd: 256
  n_head: 4
  n_layer: 6
  block_size: 128
  dropout: 0.1

training:
  batch_size: 64
  learning_rate: 0.001
  max_iters: 5000
  eval_interval: 500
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
PROMPT="The meaning of" bash scripts/generate.sh

# 생성 파라미터 변경
TEMP=1.0 TOP_K=50 MAX_TOKENS=200 bash scripts/generate.sh
```

## Testing

```bash
uv run pytest tests/ -v
```

## Architecture

전체 시스템 구조와 데이터 흐름은 [docs/architecture.md](docs/architecture.md) 를 참고하세요.

## Architecture Decision Records

프로젝트의 주요 설계 결정은 [docs/adr/](docs/adr/index.md) 에 기록되어 있습니다.

- [ADR-001: Project Structure](docs/adr/001-project-structure.md)
- [ADR-002: GPT Model Architecture](docs/adr/002-gpt-architecture.md)

### 과적합 (Overfitting)

`data/sample.txt`는 약 650자로 매우 작아 학습 초반에 과적합됩니다. 더 큰 텍스트 데이터를 `data/` 디렉토리에 추가하여 학습하세요.
