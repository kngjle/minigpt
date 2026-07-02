# ADR-001: Project Structure

**Status**: Accepted

## Context

LLM 모델을 PyTorch로 직접 구현하는 교육용 프로젝트의 디렉토리 구조를 결정해야 했다.
처음 제안된 구조는 flat layout (`uv init --app`, `main.py` in root)이었으나,
ML 프로젝트 컨벤션에 맞게 수정이 필요했다.

고려한 레퍼런스:
- **Cookiecutter Data Science** — 업계 표준, `src/` 레이아웃, `data/{raw,processed}`, `notebooks/`
- **nanoGPT (karpathy)** — 미니멀 flat 구조, `config/` + `data/`
- **PyTorch Lightning Templates** — `configs/` (YAML), `src/`, `scripts/`, `tests/`

## Decision

`uv init --package`를 사용한 **src 레이아웃**을 채택하고, 다음과 같은 디렉토리 구조로 결정했다.

```
minigpt/
├── config/             # YAML 하이퍼파라미터 설정
├── data/               # 학습 텍스트 데이터
├── scripts/            # 셸 실행 스크립트
├── src/minigpt/            # Python 패키지 (모든 소스코드)
├── tests/              # 단위 테스트
├── outputs/            # 체크포인트, 생성 결과
├── docs/adr/           # 아키텍처 결정 기록
├── pyproject.toml      # uv 프로젝트 설정
└── .python-version
```

### 논의 과정

1. `uv init --app` (flat) → `uv init --package` (src) 로 변경
   - 이유: 여러 모듈을 import 할 때 `from minigpt.xxx import Y` 형태가 자연스러움
2. `config/` 를 루트에 분리
   - YAML 설정 파일은 사람이 직접 편집하므로 소스코드와 분리
   - `src/minigpt/config.py`는 YAML을 로드하는 유틸리티만 제공
3. `scripts/` 추가
   - `uv run python -m minigpt.xxx` 를 래핑한 편의 스크립트
4. `outputs/` 디렉토리
   - 체크포인트는 `outputs/checkpoints/`에 저장 (`.gitignore` 처리)

## Consequences

- 모든 모듈은 `from minigpt.xxx import Y` 로 import 가능
- YAML 설정과 Python 코드가 명확히 분리됨
- 설정을 바꾸려면 `config/default.yaml`만 수정하면 됨
- `scripts/train.sh`, `scripts/generate.sh` 로 간편 실행
