"""Serialize all diffusion registry metadata without loading a model."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

checkout = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(checkout))
os.environ.update(VLLM_TARGET_DEVICE="cpu", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
from vllm.utils.import_utils import import_pynvml

with patch.object(import_pynvml(), "nvmlDeviceGetCount", return_value=0):
    from vllm_omni.diffusion.model_metadata import _DIFFUSION_MODEL_METADATA

    result = {name: asdict(value) for name, value in sorted(_DIFFUSION_MODEL_METADATA.items())}

Path(sys.argv[2]).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(f"Serialized {len(result)} registry entries")
