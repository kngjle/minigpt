#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

CHECKPOINT=${CHECKPOINT:-outputs/checkpoints/best.pt}
PROMPT=${PROMPT:-""}
TEMP=${TEMP:-0.8}
TOP_K=${TOP_K:-40}
MAX_TOKENS=${MAX_TOKENS:-500}

uv run python -m minigpt.generate \
    --checkpoint "$CHECKPOINT" \
    --prompt "$PROMPT" \
    --temperature "$TEMP" \
    --top-k "$TOP_K" \
    --max-new-tokens "$MAX_TOKENS"
