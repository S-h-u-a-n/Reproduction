"""Known bug signature for pytorch/pytorch issue #203485.

PASS means the reported bug is reproduced, not fixed.
"""

import pytest
import torch
import torch.nn.functional as F


def test_issue_203485():
    offsets = torch.tensor([3, 8], dtype=torch.int32)
    a = torch.ones((8, 16), requires_grad=True)
    b = torch.ones((2, 16, 32), requires_grad=True)

    # Control: multiplying by ones makes the incoming gradient a dense tensor.
    result = F.grouped_mm(a, b, offs=offsets)
    (result * torch.ones_like(result)).sum().backward()

    # Bug: sum() alone sends back an expanded gradient with strides [0, 0].
    result = F.grouped_mm(a, b, offs=offsets)
    with pytest.raises(RuntimeError, match=r"Invalid strides/sizes, got \[0, 0\] for strides and \[8, 32\] for sizes"):
        result.sum().backward()