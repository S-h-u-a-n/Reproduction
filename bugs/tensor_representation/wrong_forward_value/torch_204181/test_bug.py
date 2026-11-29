import torch


def test_issue_204181():
    expected_view = torch.tensor([
        [1., 0.],
        [0., 1.],
        [0., 0.],
        [1., 0.],
        [0., 1.],
        [0., 0.],
        [1., 0.],
    ])
    expected_base = torch.cat(
        (expected_view, torch.zeros(7, 1)), dim=1
    )

    # Control: contiguous input produces the correct complete pattern.
    reference = torch.zeros(7, 2)
    reference.fill_diagonal_(1, wrap=True)
    torch.testing.assert_close(
        reference, expected_view, rtol=0, atol=0
    )

    base = torch.zeros(7, 3)
    view = base.narrow(1, 0, 2)
    assert not view.is_contiguous()
    view.fill_diagonal_(1, wrap=True)

    # Known bug: writes base[5, 2] outside the view and misses base[6, 0].
    buggy_base = torch.tensor([
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [0., 0., 0.],
    ])

    # Verify every element of both the backing tensor and the view.
    torch.testing.assert_close(base, buggy_base, rtol=0, atol=0)
    torch.testing.assert_close(view, buggy_base[:, :2], rtol=0, atol=0)

    # Confirm that the observed results differ from the correct results.
    assert not torch.equal(base, expected_base)
    assert not torch.equal(view, expected_view)