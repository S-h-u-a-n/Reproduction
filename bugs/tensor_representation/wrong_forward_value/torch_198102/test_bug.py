import torch

def test_issue_198102():
    def fn(x):
        view = x.unfold(1, 1, 5)  # only columns 0 and 5
        view.add_(view)
        return x

    x = torch.arange(1, 25, dtype=torch.int64).reshape(4, 6)
    eager = fn(x.clone())
    compiled = torch.compile(fn, backend="aot_eager")(x.clone())

    # Eager doubles columns 0 and 5 and leaves the rest unchanged.
    assert torch.equal(eager, x * torch.tensor([2, 1, 1, 1, 1, 2]))
    # Bug: the untouched columns 1-4 become zero.
    assert torch.equal(compiled, x * torch.tensor([2, 0, 0, 0, 0, 2]))