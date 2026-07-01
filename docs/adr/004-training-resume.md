# ADR-004: Training Resume with Checkpoint

**Status**: Accepted

## Context

기존 학습 시스템은 중단(전원 종료, 코드 수정, 학습 도중 실수로 종료 등) 시
항상 처음부터 다시 학습해야 했다. `max_iters`가 커질수록
학습 시간이 늘어나면서 중단 후 재시작 비용이 증가했다.

또한 PyTorch 2.6+에서 `torch.load()`의 `weights_only` 기본값이
`True`로 변경되어, `Config` 객체가 포함된 기존 체크포인트 로드 시
`UnpicklingError`가 발생하는 문제가 있었다.

## Decision

### 1. 체크포인트에 `optimizer_state_dict` 추가

기존 체크포인트에는 `model_state_dict`만 저장되어 모델 가중치만 복원 가능했다.
AdamW는 내부적으로 `exp_avg`(모멘텀)와 `exp_avg_sq`(적응형 학습률)를 유지하는데,
이 값들이 없으면 재개 시 옵티마이저가 초기화 상태로 시작하여
처음 몇 백 스텝을 다시 적응하는 비용이 발생한다.

이를 방지하기 위해 `optimizer.state_dict()`를 체크포인트에 추가 저장한다.

| Key | Type | Description |
|-----|------|-------------|
| `optimizer_state_dict` | dict | AdamW optimizer 상태 (param_groups, state) |

### 2. 자동 재개 (Auto-resume)

`train()` 메서드에 체크포인트 로드 로직을 추가했다.

```python
def train(self, text, out_dir="outputs/checkpoints", resume_from=None):
```

- `resume_from`에 명시적 경로를 주면 해당 체크포인트 로드
- `resume_from=None`이면 `out_dir/best.pt` 자동 탐색
- 체크포인트가 없으면 처음부터 새 학습

### 3. 체크포인트에서 Config 제거

초기 구현에서는 `Config` dataclass 객체를 체크포인트에 저장했다.
이는 PyTorch 2.6+에서 `torch.load()` 기본 `weights_only=True`와 충돌하여
로드 실패를 유발했다.

해결책으로 `Config`를 체크포인트에서 완전히 제거하고,
`config/default.yaml`을 단일 진실 공급원(Single Source of Truth)으로 사용한다.
체크포인트는 PyTorch 기본 타입(dict, str, int, float)만 포함하므로
`weights_only` 기본값으로도 문제없이 로드된다.

### 4. 이전 체크포인트 비호환

이전 포맷(Config, block_size 포함)의 체크포인트는 새 코드에서 로드할 수 없다.
재개가 필요하면 새 포맷으로 다시 학습해야 한다.

### 논의 과정

- **`resume_from` 파라미터 vs 자동 탐색 단독**: 파라미터를 추가하되 `None`일 때 `best.pt`를 자동 탐색하는 하이브리드 방식으로 결정
- **데이터 경로 저장 여부**: 체크포인트에 `data_path`를 저장하는 방안을 검토했으나, `train.sh`에서 `$DATA` 변수로 관리하는 현재 방식에서 필수적이지 않다고 판단하여 보류
- **config 체크포인트 저장 여부**: 초기에는 config를 checkpoint에 저장했으나, PyTorch 2.6+ `weights_only` 기본값 변경과 충돌하여 config.yaml을 단일 진실 공급원으로 사용하는 방향으로 전환. `generate.py`도 YAML에서 직접 config를 읽도록 변경
- **`generate.py`에 config_path CLI 인자 추가 여부**: 불필요하다고 판단하여 생략. `load_checkpoint()` 내부에서 고정 경로로 읽음

### 체크포인트 구조

```
best.pt
├── model_state_dict         GPT 가중치
├── optimizer_state_dict     AdamW 상태
├── tokenizer                BPE tokenizer JSON
├── step                     저장 시점 스텝
└── val_loss                 저장 시점 validation loss
```

## Consequences

### Positive
- 학습 중단 후에도 optimizer 상태까지 완전히 복원하여 처음부터 다시 적응할 필요 없음
- `resume_from`을 다르게 지정하면 여러 실험의 특정 체크포인트를 선택적으로 재개 가능
- 체크포인트에 Config가 없으므로 `weights_only` 기본값으로 안전하게 로드 가능
- config.yaml이 단일 진실 공급원이 되어 설정 관리가 일관적

### Negative
- 학습을 모두 마친 상태(`step == max_iters - 1`)에서 다시 실행하면 루프가 빈 `range()`가 되어 조용히 종료됨
  - 사용자는 아무 일도 일어나지 않은 것처럼 보일 수 있음
- 체크포인트 파일 크기가 `optimizer_state_dict`만큼 증가 (모델 크기의 약 2배)
- 이전 포맷의 체크포인트와 호환되지 않음 (재학습 필요)

### Notes
- `data_path`와 `config`는 체크포인트에 저장되지 않음. `config/default.yaml`과 `train.sh`의 `$DATA`에 의존
- 학습 완료 후 추가 학습이 필요하면 `max_iters`를 늘리거나 `resume` 후 별도 처리 필요
