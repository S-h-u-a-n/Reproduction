"""Known bug signature for pytorch/pytorch issue #198669.

PASS means the reported bug is reproduced, not fixed.
"""

import pytest
import torch
from torch._dynamo.exc import BackendCompilerFailed

def model(a, b):
    mask = torch.eq(a, 2.0)
    return torch.softmax(torch.div(mask, b), 0)

def test_known_bug_signature():
    a = torch.arange(64., dtype=torch.float32).reshape(8, 8)
    b = torch.arange(1., 9., dtype=torch.float64)

    # Eager runs normally.
    assert torch.isfinite(model(a, b)).all()

    # Bug: Inductor's softmax rewrite negates the bool mask.
    with pytest.raises(BackendCompilerFailed, match=r"NotImplementedError: Negation.*bool tensor"):
        torch.compile(model, backend='inductor')(a, b)