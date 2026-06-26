import time
from pathlib import Path

import torch
from torch import optim

from llm.config import Config
from llm.dataset import create_dataloader
from llm.model import GPT
from llm.tokenizer import Tokenizer


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def estimate_loss(
    model: GPT,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    eval_iters: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    out = {}
    for name, loader in [("train", train_loader), ("val", val_loader)]:
        losses = []
        for i, (x, y) in enumerate(loader):
            if i >= eval_iters:
                break
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            losses.append(loss.item())
        out[name] = sum(losses) / len(losses) if losses else 0.0
    model.train()
    return out


class Trainer:
    def __init__(self, config: Config, device: str = "auto"):
        self.config = config
        self.device = self._resolve_device(device)

    def _resolve_device(self, device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def train(
        self,
        text: str,
        out_dir: str = "outputs/checkpoints",
    ):
        cfg = self.config
        device = self.device
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        tokenizer = Tokenizer(text)
        tokens = tokenizer.encode(text)

        min_len = cfg.model.block_size + 1
        n = len(tokens)
        if n < 2 * min_len:
            raise ValueError(
                f"Text too short: need at least {2 * min_len} chars, got {n}. "
                "Use a longer text or reduce model.block_size."
            )

        split = int(0.9 * n)
        train_tokens = tokens[:split]
        val_tokens = tokens[split:]

        train_loader = create_dataloader(
            train_tokens, cfg.model.block_size, cfg.training.batch_size, shuffle=True
        )
        val_loader = create_dataloader(
            val_tokens, cfg.model.block_size, cfg.training.batch_size, shuffle=False
        )

        model = GPT(
            vocab_size=tokenizer.vocab_size,
            n_embd=cfg.model.n_embd,
            n_head=cfg.model.n_head,
            n_layer=cfg.model.n_layer,
            block_size=cfg.model.block_size,
            dropout=cfg.model.dropout,
        ).to(device)

        print(f"Model parameters: {count_params(model):,}")
        print(f"Vocab size: {tokenizer.vocab_size}")
        print(f"Device: {device}")

        optimizer = optim.AdamW(model.parameters(), lr=cfg.training.learning_rate)

        for step in range(cfg.training.max_iters):
            if step % cfg.training.eval_interval == 0 or step == cfg.training.max_iters - 1:
                losses = estimate_loss(
                    model, train_loader, val_loader, cfg.training.eval_iters, device
                )
                print(
                    f"step {step:5d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f}"
                )

                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    "config": cfg,
                    "tokenizer_stoi": tokenizer.stoi,
                    "tokenizer_itos": tokenizer.itos,
                    "step": step,
                    "val_loss": losses["val"],
                }
                torch.save(checkpoint, out_path / "best.pt")

            x, y = next(iter(train_loader))
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            _, loss = model(x, y)
            loss.backward()
            optimizer.step()

        print("Training complete!")
        return model, tokenizer
