import torch
from ultralytics.nn.modules.block import C3k as Reference
from c3k import C3k


@torch.inference_mode()
def test_c3k():
    torch.manual_seed(42)
    for cfg in [dict(n=2), dict(n=1, shortcut=False, k=5), dict(n=3, g=2)]:
        ref = Reference(32, 64, **cfg).eval()
        mine = C3k(32, 64, **cfg).eval()
        mine.load_state_dict(ref.state_dict(), strict=True)
        x = torch.randn(1, 32, 56, 56)
        y, expected = mine(x), ref(x)
        diff = (y - expected).abs()
        print(cfg, tuple(y.shape), 'params', sum(p.numel() for p in mine.parameters()),
              'max error', diff.max().item(), 'mean error', diff.mean().item())
        assert y.shape == (1, 64, 56, 56)
        torch.testing.assert_close(y, expected, atol=1e-6, rtol=1e-5)
        print('PASS')


if __name__ == '__main__':
    test_c3k()
