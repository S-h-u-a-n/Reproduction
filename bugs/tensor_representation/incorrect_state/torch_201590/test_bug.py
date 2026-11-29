import pytest
import torch

def test_issue_201590():
    def true_fn(x, y):
        y.copy_(x * 2.0)
        return x[:4]

    def false_fn(x, y):
        y.copy_(x + 1.0)
        return x[:4]

    def model(pred, x, y):
        return torch.cond(pred, true_fn, false_fn, (x, y))

    # Control: same aliasing outputs, without operand mutation.
    def no_mut_true(x, y):
        return x[:4]

    def no_mut_false(x, y):
        return x[:4]

    def no_mut_model(pred, x, y):
        return torch.cond(pred, no_mut_true, no_mut_false, (x, y))

    torch._dynamo.reset()
    original = torch.arange(1.0, 5.0)
    x = original.clone()
    y = torch.zeros_like(x)
    pred = torch.tensor(True)

    with torch.no_grad():
        out = torch.compile(model, backend="aot_eager")(pred, x, y)

        torch.testing.assert_close(x, original, rtol=0, atol=0)
        torch.testing.assert_close(out, original, rtol=0, atol=0)
        torch.testing.assert_close(y, 2.0 * original, rtol=0, atol=0)

        # Bug: mutation causes the output-alias check to be bypassed.
        assert out.data_ptr() == x.data_ptr()
        assert out is not x

        # Without mutation, the same output aliasing is rejected.
        with pytest.raises(
            (RuntimeError, AssertionError), match=r"(?i)alias"
        ):
            torch.compile(no_mut_model, backend="aot_eager")(
                pred, original.clone(), torch.zeros_like(original)
            )