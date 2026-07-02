import torch
from torch.utils.data import Dataset, DataLoader


class TextDataset(Dataset):
    def __init__(self, tokens: list[int], block_size: int):
        self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.block_size = block_size

    def __len__(self) -> int:
        return max(0, len(self.tokens) - self.block_size)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.tokens[idx : idx + self.block_size]
        y = self.tokens[idx + 1 : idx + self.block_size + 1]
        return x, y


def create_dataloader(
    tokens: list[int],
    block_size: int,
    batch_size: int,
    shuffle: bool = True,
) -> DataLoader:
    dataset = TextDataset(tokens, block_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
