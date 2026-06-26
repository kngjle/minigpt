from pathlib import Path

import torch

from llm.config import Config
from llm.model import GPT
from llm.tokenizer import Tokenizer


def load_checkpoint(checkpoint_path: str, device: torch.device) -> tuple[GPT, Tokenizer, Config]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    stoi = checkpoint["tokenizer_stoi"]
    itos = checkpoint["tokenizer_itos"]
    tokenizer = Tokenizer()
    tokenizer.stoi = stoi
    tokenizer.itos = itos
    for char, idx in stoi.items():
        tokenizer.itos[idx] = char

    cfg = checkpoint.get("config", Config())

    model = GPT(
        vocab_size=len(stoi),
        n_embd=cfg.model.n_embd,
        n_head=cfg.model.n_head,
        n_layer=cfg.model.n_layer,
        block_size=cfg.model.block_size,
        dropout=0.0,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, tokenizer, cfg


def generate(
    model: GPT,
    tokenizer: Tokenizer,
    prompt: str = "",
    max_new_tokens: int = 500,
    temperature: float = 0.8,
    top_k: int = 40,
    device: torch.device | None = None,
) -> str:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if prompt:
        context = tokenizer.encode(prompt)
    else:
        context = [0]

    idx = torch.tensor([context], dtype=torch.long).to(device)

    with torch.no_grad():
        output = model.generate(idx, max_new_tokens, temperature, top_k)

    generated_tokens = output[0].tolist()
    return tokenizer.decode(generated_tokens)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best.pt")
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--max-new-tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, _ = load_checkpoint(args.checkpoint, device)

    result = generate(
        model,
        tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        device=device,
    )
    print(result)


if __name__ == "__main__":
    main()
