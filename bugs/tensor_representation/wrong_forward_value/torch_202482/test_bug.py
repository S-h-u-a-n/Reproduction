"""Known bug signature for pytorch/pytorch issue #202482.

PASS means the reported bug is reproduced, not fixed.
"""

import torch
import torch.nn.functional as F

def f(a, x, w, idx_a, idx_b):
    b = F.linear(x, w)
    out = torch.cat([a, b], dim=0)
    out[idx_a] = a
    out[idx_b] = b
    return out

def test_known_bug_signature():
    a = torch.arange(1., 19.).reshape(6, 3) / 5
    x = torch.arange(1., 21.).reshape(4, 5) / 11
    w = torch.arange(1., 16.).reshape(3, 5) / 7
    idx_a = torch.tensor([6, 0, 8, 2, 4, 9])
    idx_b = torch.tensor([1, 3, 5, 7])

    # Eager puts every row of a and b in the requested place.
    eager = f(a, x, w, idx_a, idx_b)
    torch.testing.assert_close(eager[idx_a], a)
    torch.testing.assert_close(eager[idx_b], F.linear(x, w))

    # Bug: b lives in rows 6-9 of out. Writing a overwrites rows 6, 8 and 9,
    # so b[0], b[2] and b[3] are read back as a[0], a[2] and a[5].
    buggy = eager.clone()
    buggy[[1, 5, 7]] = a[[0, 2, 5]]
    compiled = torch.compile(f, backend='inductor', fullgraph=True)(a, x, w, idx_a, idx_b)
    torch.testing.assert_close(compiled, buggy)