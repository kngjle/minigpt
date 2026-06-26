from llm.tokenizer import Tokenizer


def test_fit_and_vocab():
    tok = Tokenizer("hello")
    assert tok.vocab_size == 4


def test_encode_decode():
    tok = Tokenizer("abc")
    encoded = tok.encode("abc")
    assert encoded == [0, 1, 2]
    decoded = tok.decode(encoded)
    assert decoded == "abc"


def test_empty_text():
    tok = Tokenizer("")
    assert tok.vocab_size == 0


def test_roundtrip():
    text = "hello world!"
    tok = Tokenizer(text)
    assert tok.decode(tok.encode(text)) == text


def test_unknown_char_raises():
    tok = Tokenizer("abc")
    try:
        tok.encode("d")
        assert False, "should have raised KeyError"
    except KeyError:
        pass
