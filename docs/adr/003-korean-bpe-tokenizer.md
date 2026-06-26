# ADR-003: Korean Language Support with BPE Tokenizer

**Status**: Accepted

## Context

초기 프로젝트는 영문 데이터 학습을 가정하고 character-level tokenizer를 사용했다.
한국어 데이터로 학습하려면 character-level 방식의 한계를 해결할 방법이 필요했다.

Character-level tokenizer의 문제점:
- 한국어는 초/중/종성 조합으로 수만 개의 음절이 존재하여 어휘 크기가 급증
- 동일한 문맥 길이 대비 처리 가능한 텍스트 범위가 좁음
- 형태소 단위의 언어적 패턴을 학습하기 어려움

## Decision

### 1. BPE (Byte-Pair Encoding) Tokenizer 도입

HuggingFace `tokenizers` 라이브러리를 사용하여 BPE 기반 토크나이저로 교체했다.

| 항목 | 기존 (character-level) | 변경 (BPE) |
|------|----------------------|-----------|
| encode 방식 | 문자 1개 → ID 1개 | 바이트 쌍 병합 → 서브워드 토큰 |
| 구현 | 직접 구현 (`dict[str, int]`) | `tokenizers.Tokenizer` (BPE model) |
| 의존성 | 없음 | `tokenizers>=0.21.1` |
| 직렬화 | `stoi`/`itos` dict 저장 | `to_str()` JSON 직렬화 |

Tokenizer 세부 구성:
- **Normalizer**: NFC (유니코드 정규화)
- **Pre-tokenizer**: ByteLevel (모든 유니코드 처리 가능, `add_prefix_space=False`)
- **Decoder**: ByteLevel (복원)
- **Special tokens**: `<pad>`, `<s>`, `</s>`, `<unk>`

### 2. 설정 변경

`config/default.yaml`의 기본값을 한국어 학습에 적합하게 조정했다.

| 필드 | 이전 | 변경 | 이유 |
|------|------|------|------|
| `vocab_size` | 128 | 4096 | BPE 상한. 데이터에 따라 실제 크기는 자동 결정 |
| `block_size` | 128 | 256 | BPE 기준 ~900자(4~6문장) 커버, 한국어 장거리 의존성 학습 |
| `max_iters` | 5000 | 10000 | vocab 증가로 더 많은 학습 스텝 필요 |
| `eval_interval` | 500 | 1000 | 학습 시간 증가에 따른 평가 주기 조정 |

### 3. Trainer 내구성 향상

작은 샘플 데이터로도 코드 검증이 가능하도록 Trainer에 자동 적응 로직을 추가했다.

- 데이터가 `block_size`보다 작으면 자동으로 `block_size` 축소
- 90/10 검증셋 분할이 불가능하면 검증 없이 학습 진행
- `eval_iters`를 실제 데이터 크기에 맞게 조정
- 체크포인트에 학습 당시의 실제 `block_size` 저장

### 4. 체크포인트 포맷 변경

| Key | 이전 | 변경 |
|-----|------|------|
| `tokenizer_stoi` | `dict[str, int]` | 삭제 → `tokenizer`로 통합 |
| `tokenizer_itos` | `dict[int, str]` | 삭제 → `tokenizer`로 통합 |
| `tokenizer` | 없음 | BPE tokenizer JSON 직렬화 문자열 |
| `block_size` | 없음 (config에서 추론) | 학습에 사용된 실제 block_size |

## Consequences

- **Token 압축**: 한글 ~3.5글자당 1토큰으로 압축, 더 긴 문맥 처리 가능
- **의존성 추가**: `tokenizers` 라이브러리 필요
- **과거 체크포인트 비호환**: 이전 format의 체크포인트는 로드 불가
- **설정과 데이터 분리**: `config/default.yaml`은 큰 데이터 기준 최적값 유지, 샘플에서는 Trainer가 자동 조정
- **테스트 강화**: BPE roundtrip, 한글 encode/decode, serialize/deserialize 테스트 추가
