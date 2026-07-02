from minigpt.tokenizer import Tokenizer


def test_fit_and_vocab():
    tok = Tokenizer("hello", vocab_size=100)
    assert tok.vocab_size > 0


def test_encode_decode():
    tok = Tokenizer("abc def ghi", vocab_size=100)
    encoded = tok.encode("abc")
    decoded = tok.decode(encoded)
    assert decoded == "abc"


def test_empty_text():
    tok = Tokenizer("")
    assert tok.vocab_size > 0


def test_roundtrip():
    text = "hello world!"
    tok = Tokenizer(text, vocab_size=200)
    assert tok.decode(tok.encode(text)) == text


def test_korean():
    text = "안녕하세요. 한국어 테스트입니다."
    tok = Tokenizer(text, vocab_size=200)
    encoded = tok.encode(text)
    decoded = tok.decode(encoded)
    assert decoded == text


def test_serialize_deserialize():
    text = "hello world"
    tok = Tokenizer(text, vocab_size=100)
    data = tok.serialize()
    tok2 = Tokenizer()
    tok2.deserialize(data)
    assert tok2.decode(tok2.encode("hello")) == "hello"
    assert tok2.vocab_size == tok.vocab_size
