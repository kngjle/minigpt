import math
from pathlib import Path

import torch
from torch import optim
from torch.utils.tensorboard import SummaryWriter

from minigpt.config import Config
from minigpt.dataset import create_dataloader
from minigpt.model import GPT
from minigpt.tokenizer import Tokenizer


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
        resume_from: str | None = None,
    ):
        cfg = self.config
        device = self.device
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        log_dir = out_path.parent / "tensorboard"
        log_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(log_dir))

        tokenizer = Tokenizer(text, vocab_size=cfg.model.vocab_size)
        tokens = tokenizer.encode(text)
        n = len(tokens)

        block_size = min(cfg.model.block_size, max(8, n - 2))
        if block_size < cfg.model.block_size:
            print(
                f"Warning: data too small ({n} tokens), using block_size={block_size} "
                f"instead of configured {cfg.model.block_size}"
            )

        min_len = block_size + 1
        if n < min_len:
            raise ValueError(
                f"Need at least {min_len} tokens for block_size={block_size}, got {n}"
            )

        if n < 2 * min_len:
            print(f"Warning: limited data ({n} tokens), skipping validation split")
            train_tokens = tokens[:min_len]
            val_tokens = tokens[min_len:]
        else:
            split = int(0.9 * n)
            train_tokens = tokens[:split]
            val_tokens = tokens[split:]

        train_loader = create_dataloader(
            train_tokens, block_size, cfg.training.batch_size, shuffle=True
        )
        val_loader = create_dataloader(
            val_tokens, block_size, cfg.training.batch_size, shuffle=False
        )

        model = GPT(
            vocab_size=tokenizer.vocab_size,
            n_embd=cfg.model.n_embd,
            n_head=cfg.model.n_head,
            n_layer=cfg.model.n_layer,
            block_size=block_size,
            dropout=cfg.model.dropout,
        ).to(device)

        print(f"Model parameters: {count_params(model):,}")
        print(f"Vocab size: {tokenizer.vocab_size}")
        print(f"Block size: {block_size}")
        print(f"Device: {device}")

        optimizer = optim.AdamW(model.parameters(), lr=cfg.training.learning_rate)

        start_step = -1
        if resume_from is not None:
            ckpt_path = Path(resume_from)
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        else:
            ckpt_path = out_path / "best.pt"

        if ckpt_path.exists():
            checkpoint = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_step = checkpoint["step"]
            print(f"Resumed from {ckpt_path} (step {start_step})")

        for step in range(start_step + 1, cfg.training.max_iters):
            if step % cfg.training.eval_interval == 0 or step == cfg.training.max_iters - 1:
                eval_iters = min(cfg.training.eval_iters, len(train_loader), len(val_loader) or 1)
                losses = estimate_loss(
                    model, train_loader, val_loader, eval_iters, device
                )
                print(
                    f"step {step:5d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f}"
                )
                writer.add_scalar("train/loss", losses["train"], step)
                writer.add_scalar("val/loss", losses["val"], step)
                writer.add_scalar("val/perplexity", math.exp(losses["val"]), step)

                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "tokenizer": tokenizer.serialize(),
                    "step": step,
                    "val_loss": losses["val"],
                }
                torch.save(checkpoint, out_path / "best.pt")

            batch = next(iter(train_loader))
            if batch is None:
                continue
            x, y = batch
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            _, loss = model(x, y)
            loss.backward()

            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    total_norm += p.grad.norm().item() ** 2
            writer.add_scalar("params/grad_norm", total_norm ** 0.5, step)

            optimizer.step()

        print("Training complete!")
        writer.close()
        return model, tokenizer
