from tokenizers import Tokenizer as HFTokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.normalizers import NFC


class Tokenizer:
    def __init__(self, text: str | None = None, vocab_size: int = 4096):
        self._vocab_size_limit = vocab_size
        self._tokenizer: HFTokenizer | None = None
        if text is not None:
            self.fit(text, vocab_size)

    def fit(self, text: str, vocab_size: int | None = None):
        vs = vocab_size or self._vocab_size_limit
        self._tokenizer = HFTokenizer(BPE())
        self._tokenizer.normalizer = NFC()
        self._tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        self._tokenizer.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=vs,
            special_tokens=["<pad>", "<s>", "</s>", "<unk>"],
            show_progress=False,
        )
        self._tokenizer.train_from_iterator([text], trainer=trainer)

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text).ids

    def decode(self, tokens: list[int]) -> str:
        return self._tokenizer.decode(tokens)

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    def serialize(self) -> str:
        return self._tokenizer.to_str()

    def deserialize(self, data: str):
        self._tokenizer = HFTokenizer.from_str(data)
