# ADR-002: GPT Model Architecture

**Status**: Accepted

## Context

Decoder-only Transformer(GPT)를 PyTorch로 직접 구현하여
작은 규모의 텍스트 데이터로 학습하고 텍스트를 생성할 수 있는 모델이 필요했다.
목표는 교육용이므로 단순하고 이해하기 쉬운 구현에 중점을 두었다.

## Decision

### 전체 구조

```
GPT
├── token_embedding (nn.Embedding)
├── pos_embedding (nn.Embedding, 학습 가능)
├── TransformerBlock × N
│   ├── LayerNorm + MultiHeadAttention (masked)
│   └── LayerNorm + FeedForward (GELU, 4x expansion)
├── final LayerNorm
└── lm_head (nn.Linear → logits)
```

### 상세 설계

| Component | 구현 |
|-----------|------|
| **Attention** | Scaled dot-product, causal mask (triangular), single QKV projection |
| **FeedForward** | Linear(4×) → GELU → Linear(÷4) + Dropout |
| **Positional Encoding** | Learned embedding (`nn.Embedding(block_size, n_embd)`) |
| **Normalization** | Pre-LayerNorm (각 block의 attention/FFN 이전) |
| **Weight Init** | Normal(0, 0.02), bias zero |

### 논의 과정

- **Decoder-only 선택**: GPT 스타일로 텍스트 생성에 적합. Encoder-Decoder (T5)는 번역 등에 적합하나 학습이 더 복잡함
- **Character-level tokenizer**: BPE/서브워드보다 구현이 단순하고 교육적. 단점으로 더 긴 시퀀스 필요
- **GELU vs ReLU**: GELU가 최신 트렌드, 부드러운 비선형성 제공
- **Pre-LayerNorm**: 최근 GPT에서 주로 사용, 학습 안정성에 유리
- **generate()에 temperature + top-k 내장**: 추론 시 다양한 샘플링 전략 실험 가능

### config/default.yaml 기준 파라미터
- vocab_size: 128 (데이터에 따라 실제 사용된 글자 수로 오버라이드)
- n_embd: 256, n_head: 4, n_layer: 6, block_size: 128
- 총 파라미터: **~4.8M** (vocab_size=128 기준)
- Dropout: 0.1 (학습 시), 0.0 (추론 시)

## Consequences

- 학습 시간: CPU 기준 약 25분 (5000 steps, 4.8M params)
- 간단한 텍스트 패턴 학습 가능, 대규모 언어 모델링에는 부적합
- Character-level tokenizer로 인해 block_size보다 긴 문장 처리 불가
- 모든 컴포넌트가 단일 파일(`model.py`)에 있어 교육용으로 이해하기 쉬움
