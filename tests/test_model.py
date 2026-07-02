import torch

from minigpt.model import GPT


def test_gpt_forward():
    model = GPT(vocab_size=16, n_embd=32, n_head=2, n_layer=2, block_size=8)
    x = torch.randint(0, 16, (2, 8))
    logits, loss = model(x, targets=x)
    assert logits.shape == (2, 8, 16)
    assert loss is not None
    assert loss.item() > 0


def test_gpt_no_target():
    model = GPT(vocab_size=16, n_embd=32, n_head=2, n_layer=2, block_size=8)
    x = torch.randint(0, 16, (2, 8))
    logits, loss = model(x)
    assert logits.shape == (2, 8, 16)
    assert loss is None


def test_gpt_generate():
    model = GPT(vocab_size=16, n_embd=32, n_head=2, n_layer=2, block_size=8)
    model.eval()
    x = torch.zeros((1, 1), dtype=torch.long)
    out = model.generate(x, max_new_tokens=5, temperature=1.0)
    assert out.shape == (1, 6)


def test_gpt_block_size_assertion():
    model = GPT(vocab_size=16, n_embd=32, n_head=2, n_layer=2, block_size=8)
    x = torch.randint(0, 16, (1, 10))
    try:
        model(x)
        assert False, "should have raised assertion for exceeding block_size"
    except AssertionError:
        pass
