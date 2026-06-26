class Tokenizer:
    def __init__(self, text: str | None = None):
        self.stoi: dict[str, int] = {}
        self.itos: dict[int, str] = {}
        if text is not None:
            self.fit(text)

    def fit(self, text: str):
        chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, tokens: list[int]) -> str:
        return "".join(self.itos[t] for t in tokens)

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)
