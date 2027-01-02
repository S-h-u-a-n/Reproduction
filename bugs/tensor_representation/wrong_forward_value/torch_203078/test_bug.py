"""Known bug signature for pytorch/pytorch issue #203078.

PASS means the reported bug is reproduced, not fixed.
"""

import torch


def test_issue_203078():
    base = torch.zeros(3, 32)
    index = torch.tensor([[0], [2]]).expand(2, 16)
    src = torch.ones(2, 16)
    assert index.stride() == (1, 0)  # trigger: expanded index

    expected = torch.zeros(3, 32)
    expected[[0, 2], :16] = 1.
    buggy = torch.zeros(3, 32)
    buggy[[0, 1], :16] = 1.

    # A contiguous index with the same values works.
    assert torch.equal(base.scatter_add(0, index.contiguous(), src), expected)
    # Bug: row 2 is written at offset 2 * 16 instead of 2 * 32, which is row 1.
    assert torch.equal(base.scatter_add(0, index, src), buggy)
    assert torch.equal(base.scatter_reduce(0, index, src, "sum"), buggy)