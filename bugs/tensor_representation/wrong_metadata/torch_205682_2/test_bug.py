"""Known-bug signature for pytorch/pytorch#205682: lost dtype promotion.

PASS means the reported bug is reproduced, not fixed.
"""

import torch


def test_known_bug_signature():
    def f(a, b):
        return torch.cat((a, b), dim=1).split([3, 3], dim=1)

    a = torch.tensor([[1, 2, 3]], dtype=torch.int32)
    b = torch.tensor([[4., 5., 6.]], dtype=torch.float32)

    # Eager control: both outputs inherit cat's promoted dtype.
    expected = f(a, b)
    torch.testing.assert_close(
        expected[0], a.to(torch.float32), rtol=0, atol=0
    )
    torch.testing.assert_close(expected[1], b, rtol=0, atol=0)

    # Known bug: the first output retains int32 instead of float32.
    compiled = torch.compile(f, backend="inductor", fullgraph=True)
    actual = compiled(a.clone(), b.clone())
    torch.testing.assert_close(actual[0], a, rtol=0, atol=0)
    torch.testing.assert_close(actual[1], b, rtol=0, atol=0)
    assert actual[0].dtype != expected[0].dtype