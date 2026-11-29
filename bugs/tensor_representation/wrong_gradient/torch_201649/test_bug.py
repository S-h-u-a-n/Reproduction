"""Known PyTorch bug signature — pytorch/pytorch#201649.

PASS means the reported bug reproduced, not that PyTorch is fixed.
"""

import torch


@torch.compiler.nested_compile_region
def region(a, b):
    return a * b


def fn(x, y):
    return region(x, x + 1).sum() + region(y, y + 1).sum()


def test_known_bug_signature():
    x = torch.arange(1.0, 17.0).reshape(4, 4) / 7
    y = torch.arange(31.0, 47.0).reshape(4, 4) / 11
    xc = x.clone().requires_grad_()
    yc = y.clone().requires_grad_()
    xr = x.clone().requires_grad_()
    yr = y.clone().requires_grad_()

    torch._dynamo.reset()
    out = torch.compile(fn, backend="inductor", fullgraph=True)(xc, yc)
    out.backward()

    expected_out = fn(xr, yr)
    expected_out.backward()

    # Forward remains correct.
    torch.testing.assert_close(out.detach(), expected_out.detach())

    assert xr.grad is not None and yr.grad is not None
    assert xc.grad is not None and yc.grad is not None

    # Eager gradients agree with the analytical derivatives.
    torch.testing.assert_close(xr.grad, 2 * x + 1, rtol=0, atol=1e-5)
    torch.testing.assert_close(yr.grad, 2 * y + 1, rtol=0, atol=1e-5)

    # The second region's gradient remains correct.
    torch.testing.assert_close(yc.grad, yr.grad, rtol=0, atol=1e-5)

    # The first region's gradient matches the reported wrong result.
    torch.testing.assert_close(xc.grad, x + y + 1, rtol=0, atol=1e-5)
    assert not torch.allclose(xc.grad, xr.grad, rtol=0, atol=1e-5)