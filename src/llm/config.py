from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int = 128
    n_embd: int = 256
    n_head: int = 4
    n_layer: int = 6
    block_size: int = 128
    dropout: float = 0.1


@dataclass
class TrainingConfig:
    batch_size: int = 64
    learning_rate: float = 0.001
    max_iters: int = 5000
    eval_interval: int = 500
    eval_iters: int = 200
    warmup_iters: int = 100


@dataclass
class GenerateConfig:
    temperature: float = 0.8
    top_k: int = 40
    max_new_tokens: int = 500


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    generate: GenerateConfig = field(default_factory=GenerateConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        import yaml

        path = Path(path)
        if not path.exists():
            return cls()

        with open(path) as f:
            data = yaml.safe_load(f)

        model_cfg = ModelConfig(**(data.get("model", {})))
        train_cfg = TrainingConfig(**(data.get("training", {})))
        gen_cfg = GenerateConfig(**(data.get("generate", {})))

        return cls(model=model_cfg, training=train_cfg, generate=gen_cfg)
