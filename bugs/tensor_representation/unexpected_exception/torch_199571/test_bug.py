"""Known bug signature for pytorch/pytorch issue #199571.

PASS means the reported bug is reproduced, not fixed.
"""

import pytest
import torch

def f(a, b):
    return torch.imag(torch.linalg.solve(a, b, left=False))

def test_known_bug_signature():
    a = torch.tensor([[3+1j, 0.5+0.3j], [0.2-0.1j, 2+1j]], dtype=torch.complex64)
    b = torch.tensor([[2+0.2j, 1-0.5j], [0.1+0.3j, 4-1j]], dtype=torch.complex64)

    # Trigger: left=False returns a tensor with an unresolved conjugate bit.
    assert torch.linalg.solve(a, b, left=False).is_conj()
    # Eager handles it normally.
    assert torch.isfinite(f(a, b)).all()

    # Bug: the compiled graph does not know about the conjugate bit.
    with pytest.raises(RuntimeError, match="view_as_real doesn't work on unresolved conjugated tensor"):
        torch.compile(f, backend='aot_eager', fullgraph=True)(a, b)