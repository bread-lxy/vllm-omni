"""Run real Omni unit tests with only GPU discovery disabled for CPU validation."""

import os
from pathlib import Path
import sys
from unittest.mock import patch


if len(sys.argv) < 3:
    raise SystemExit("usage: run_omni_pytest.py REPO PYTEST_ARGS...")

repo = Path(sys.argv[1]).resolve(strict=True)
os.chdir(repo)
sys.path.insert(0, str(repo))
os.environ["VLLM_TARGET_DEVICE"] = "cpu"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import vllm
from vllm.platforms import current_platform
from vllm.utils.import_utils import import_pynvml

assert torch.version.cuda is None, torch.__version__
assert current_platform.is_cpu(), type(current_platform)
current_platform.import_kernels()

# The WSL host exposes an NVIDIA device even with CPU-only PyTorch installed.
# Keep Omni's resolver and existing fallback platform intact; replace only its
# external hardware-discovery result before importing the actual Omni package.
with patch.object(import_pynvml(), "nvmlDeviceGetCount", return_value=0):
    import vllm_omni.platforms as platforms
    import pytest

    assert platforms.current_omni_platform.device_type == "cpu", type(platforms.current_omni_platform)
    print(
        f"CPU test boundary: torch={torch.__version__}, vllm={vllm.__version__}, "
        f"vllm_platform={type(current_platform).__name__}, "
        f"omni_platform={type(platforms.current_omni_platform).__name__}; "
        "only NVML device count is replaced by this runner."
    )
    raise SystemExit(pytest.main(sys.argv[2:]))
