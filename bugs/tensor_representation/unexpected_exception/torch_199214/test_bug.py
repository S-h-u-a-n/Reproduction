"""Known bug signature for pytorch/pytorch issue #199214.

PASS means the reported bug is reproduced, not fixed.
"""

import pytest
import torch
from torch._dynamo.exc import BackendCompilerFailed

def f(x):
    a = torch.dequantize(x)  # returns x itself, since x is not quantized
    b = torch.trunc_(x)
    return a, b

def test_known_bug_signature():
    # Eager: a and b both alias x, so both see the truncated value.
    a, b = f(torch.tensor([1.7]))
    assert a.item() == 1.0 and b.item() == 1.0

    # Bug: the mutation is written back to dequantize's output, not the input.
    with pytest.raises(BackendCompilerFailed, match=r"AssertionError: n=copy_, n\.args\[0\]=dequantize"):
        torch.compile(f, backend='inductor')(torch.tensor([1.7]))