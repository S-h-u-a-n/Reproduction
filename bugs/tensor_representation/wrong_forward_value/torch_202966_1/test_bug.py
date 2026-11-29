"""Reproduce the batched Wishart KL reduction bug in issue #202966.

PASS means the reported bug reproduced, not that PyTorch is fixed.
"""

import torch
from torch.distributions import Wishart, kl_divergence


def test_issue_202966_batch_reduction():
    dtype = torch.float64
    diagonal = torch.tensor(
        [
            [1.2, 1.5, 1.8],
            [1.4, 2.0, 2.5],
            [2.0, 1.3, 1.7],
            [1.1, 2.1, 3.1],
            [2.2, 2.3, 2.4],
        ],
        dtype=dtype,
    )
    covariance = torch.diag_embed(diagonal)
    df = torch.tensor([4., 6., 10., 20., 50.], dtype=dtype)
    q = Wishart(
        torch.tensor(5.0, dtype=dtype),
        covariance_matrix=torch.eye(3, dtype=dtype),
    )

    actual = kl_divergence(
        Wishart(df, covariance_matrix=covariance), q
    )
    looped = torch.stack([
        kl_divergence(
            Wishart(df[i], covariance_matrix=covariance[i]), q
        )
        for i in range(len(df))
    ])

    # Closed-form KL(W_3(df, V) || W_3(5, I)), for diagonal V.
    psi = torch.digamma(
        (df[:, None] - torch.arange(3, dtype=dtype)) / 2
    ).sum(-1)
    logdet = diagonal.log().sum(-1)
    reference = (
        (df - 5) * psi / 2
        - 5 * logdet / 2
        + df * (diagonal.sum(-1) - 3) / 2
        + torch.mvlgamma(torch.tensor(2.5, dtype=dtype), 3)
        - torch.mvlgamma(df / 2, 3)
    )

    # Control: unbatched calls agree with the analytical formula.
    torch.testing.assert_close(
        looped, reference, rtol=1e-10, atol=1e-10
    )

    # Bug: the df term is reduced across the batch.
    df_term = (5 - df) / 2 * (
        logdet + 3 * torch.log(torch.tensor(2.0, dtype=dtype)) + psi
    )
    buggy = reference + df_term - df_term.sum()

    torch.testing.assert_close(
        actual, buggy, rtol=1e-10, atol=1e-10
    )
    assert not torch.allclose(
        actual, reference, rtol=1e-10, atol=1e-10
    )