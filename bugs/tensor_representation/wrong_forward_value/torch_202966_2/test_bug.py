"""Reproduce the Wishart KL parameter-gradient disconnection in #202966.

PASS means the reported bug reproduced, not that PyTorch is fixed.
"""

import torch
from torch.distributions import Wishart, kl_divergence


def test_issue_202966_parameter_gradients():
    dtype = torch.float64
    df = torch.tensor(6.0, dtype=dtype, requires_grad=True)
    diagonal = torch.tensor(
        [1.4, 2.0, 2.5], dtype=dtype, requires_grad=True
    )
    q = Wishart(
        torch.tensor(5.0, dtype=dtype),
        covariance_matrix=torch.eye(3, dtype=dtype),
    )

    def closed_form(degrees, diag):
        # KL(W_3(degrees, diag(diag)) || W_3(5, I)).
        psi = torch.digamma(
            (degrees - torch.arange(3, dtype=dtype)) / 2
        ).sum()
        return (
            (degrees - 5) * psi / 2
            - 5 * diag.log().sum() / 2
            + degrees * (diag.sum() - 3) / 2
            + torch.mvlgamma(torch.tensor(2.5, dtype=dtype), 3)
            - torch.mvlgamma(degrees / 2, 3)
        )

    actual = kl_divergence(
        Wishart(df, covariance_matrix=torch.diag(diagonal)), q
    )
    reference = closed_form(df, diagonal)

    # Control: the unbatched KL value is correct.
    torch.testing.assert_close(
        actual, reference, rtol=1e-10, atol=1e-10
    )

    # Bug: the result requires grad but is disconnected from p's parameters.
    assert actual.requires_grad
    grad_df, grad_diag = torch.autograd.grad(
        actual, (df, diagonal), allow_unused=True
    )
    assert grad_df is None
    assert grad_diag is None

    # The analytical KL has finite, nonzero parameter gradients.
    reference_grads = torch.autograd.grad(
        reference, (df, diagonal)
    )
    for grad in reference_grads:
        assert torch.isfinite(grad).all().item()
        assert torch.count_nonzero(grad).item() > 0

    # Cross-check the df derivative using finite differences of actual KL.
    def scalar_kl(degrees):
        return kl_divergence(
            Wishart(
                degrees,
                covariance_matrix=torch.diag(diagonal.detach()),
            ),
            q,
        )

    h = 1e-4
    df_value = df.detach()
    finite_difference = (
        scalar_kl(df_value + h) - scalar_kl(df_value - h)
    ) / (2 * h)
    torch.testing.assert_close(
        reference_grads[0],
        finite_difference,
        rtol=1e-6,
        atol=1e-7,
    )