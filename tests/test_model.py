import torch

from moelm import LM, Config


def tiny(**k):
    torch.manual_seed(0)
    return LM(Config(vocab=20, dim=32, layers=2, heads=4, kv_heads=2, hidden=32, ctx=32, dropout=0.0, **k))


def test_cache_matches_full_forward():
    m = tiny(experts=4)
    p = torch.randint(20, (2, 5))
    assert torch.equal(m.generate(p, 20, 0, use_cache=True), m.generate(p, 20, 0, use_cache=False))


def test_causality():
    m = tiny(experts=4).eval()
    x = torch.randint(20, (1, 16))
    y = x.clone()
    y[0, 10:] = (y[0, 10:] + 1) % 20
    assert torch.allclose(m(x)[0][:, :10], m(y)[0][:, :10], atol=1e-5)


def test_router_load_sums_to_one_and_gets_gradient():
    m = tiny(experts=4)
    x = torch.randint(20, (2, 16))
    _, loss = m(x, x)
    (loss + m.aux_loss()).backward()
    for layer in m.moe_layers():
        assert abs(layer.load.sum().item() - 1) < 1e-5
        assert layer.gate.weight.grad.abs().sum() > 0
