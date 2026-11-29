import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("state", torch.tensor(1, dtype=torch.int64))
        self.register_buffer("flag", torch.tensor(True))


def test_issue_203921():
    model = Model()
    averaged = AveragedModel(
        model,
        use_buffers=True,
        multi_avg_fn=get_ema_multi_avg_fn(0.9),
    )

    # The first update copies the initial model state.
    averaged.update_parameters(model)
    torch.testing.assert_close(
        averaged.module.weight, torch.tensor(1.0), rtol=0, atol=0
    )
    assert averaged.module.state.item() == 1
    assert averaged.module.flag.item() is True

    with torch.no_grad():
        model.weight.fill_(3.0)
        model.state.fill_(2)
        model.flag.fill_(False)

    averaged.update_parameters(model)
    assert averaged.n_averaged.item() == 2

    # Floating-point EMA is correct: 0.9 * 1 + 0.1 * 3 = 1.2.
    torch.testing.assert_close(
        averaged.module.weight, torch.tensor(1.2), rtol=0, atol=1e-6
    )

    # Bug: discrete buffers remain stale instead of copying source values.
    assert model.state.item() == 2
    assert averaged.module.state.item() == 1

    assert model.flag.item() is False
    assert averaged.module.flag.item() is True