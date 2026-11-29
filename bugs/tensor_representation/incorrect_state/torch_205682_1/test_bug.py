"""Known-bug signature for pytorch/pytorch#205682: output aliases input.

PASS means the reported bug is reproduced, not fixed.
"""

import torch


def test_known_bug_signature():
    def f(a, b):
        return torch.cat((a, b), dim=1).split([3, 3], dim=1)

    a = torch.tensor([[1, 2, 3]], dtype=torch.int64)
    b = torch.tensor([[4, 5, 6]], dtype=torch.int64)

    # Eager control: modifying the output does not modify the input.
    eager_input = a.clone()
    eager_part, _ = f(eager_input, b.clone())
    torch.testing.assert_close(eager_part, a, rtol=0, atol=0)
    eager_part.add_(10)
    torch.testing.assert_close(eager_part, a + 10, rtol=0, atol=0)
    torch.testing.assert_close(eager_input, a, rtol=0, atol=0)

    # Known bug: modifying the compiled output also modifies its input.
    compiled = torch.compile(f, backend="inductor", fullgraph=True)
    x, y = a.clone(), b.clone()
    part, _ = compiled(x, y)
    torch.testing.assert_close(part, a, rtol=0, atol=0)
    part.add_(10)
    torch.testing.assert_close(part, a + 10, rtol=0, atol=0)
    torch.testing.assert_close(x, a + 10, rtol=0, atol=0)
    assert not torch.equal(x, a)