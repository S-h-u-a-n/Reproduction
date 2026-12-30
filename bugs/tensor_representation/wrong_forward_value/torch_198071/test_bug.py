"""Known bug signature for pytorch/pytorch issue #198071.

PASS means the reported bug is reproduced, not fixed.
"""

import torch

def fn(t):
    return torch.clamp(t, max=300)

def test_known_bug_signature():
    x = torch.tensor([-128, -3, 0, 5, 127], dtype=torch.int8)

    # Eager returns x unchanged on 2.15.0 (2.14.0 raises an error instead).
    eager = fn(x.clone())
    torch.testing.assert_close(eager, x, rtol=0, atol=0)

    # Bug: the bound 300 wraps to 44 as int8, so 127 is clamped to 44.
    compiled = torch.compile(fn, backend='inductor')(x)
    assert compiled.tolist() == [-128, -3, 0, 5, 44]