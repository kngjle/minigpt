#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

CONFIG=${CONFIG:-config/default.yaml}
DATA=${DATA:-data/sample.txt}

uv run python -c "
from minigpt.config import Config
from minigpt.trainer import Trainer

cfg = Config.from_yaml('$CONFIG')
with open('$DATA') as f:
    text = f.read()

trainer = Trainer(cfg)
trainer.train(text)
"
