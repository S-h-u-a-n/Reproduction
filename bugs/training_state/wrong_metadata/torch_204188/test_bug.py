# Source: https://github.com/pytorch/pytorch/issues/204188
# PASS means the reported bug reproduced, not that PyTorch is fixed.

from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import DefaultSavePlanner


def _reproduce():
    old = torch.tensor(
        [[1024., 1.], [1., 255.]], dtype=torch.bfloat16
    )
    new = torch.tensor(
        [[1025., 1.], [1.00390625, 255.]], dtype=torch.float16
    )

    with tempfile.TemporaryDirectory(prefix="mirage-dcp-") as temp:
        root = Path(temp)

        # First save establishes the class-level cache with bfloat16.
        first = dcp.save(
            {"x": old},
            checkpoint_id=root / "first",
            planner=DefaultSavePlanner(enable_plan_caching=True),
            no_dist=True,
        )
        assert first.state_dict_metadata["x"].properties.dtype == old.dtype

        # A different planner instance still shares the class-level cache.
        second = dcp.save(
            {"x": new},
            checkpoint_id=root / "second",
            planner=DefaultSavePlanner(enable_plan_caching=True),
            no_dist=True,
        )
        actual_dtype = second.state_dict_metadata["x"].properties.dtype

        # Bug: the second save returns stale bfloat16 metadata.
        assert actual_dtype == torch.bfloat16, (
            f"Expected stale bfloat16 metadata, got {actual_dtype}"
        )
        assert actual_dtype != new.dtype

        # Control: disabling caching preserves the new tensor's dtype.
        cold = dcp.save(
            {"x": new},
            checkpoint_id=root / "fresh",
            planner=DefaultSavePlanner(enable_plan_caching=False),
            no_dist=True,
        )
        assert cold.state_dict_metadata["x"].properties.dtype == new.dtype


def test_issue_204188():
    # A fresh process isolates the planner cache from other tests and reruns.
    result = subprocess.run(
        [sys.executable, "-I", str(Path(__file__).resolve())],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"Reproducer failed with exit code {result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )


if __name__ == "__main__":
    _reproduce()