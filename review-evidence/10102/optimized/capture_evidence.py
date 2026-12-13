"""Capture CPU/API regression evidence with real request handlers and fixture engines.

Usage: python capture_evidence.py CHECKOUT OUTPUT_DIRECTORY
Run in the same Python environment as the repository's CPU tests. Only NVML
device discovery is replaced on GPU-visible CPU hosts. The selected repository
tests own their engine and network fixtures; this script records their inputs,
responses and handler-boundary images without changing their assertions.
"""

import base64
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from unittest.mock import patch

checkout = Path(sys.argv[1]).resolve(strict=True)
destination = Path(sys.argv[2]).resolve()
destination.mkdir(parents=True, exist_ok=True)
os.chdir(checkout)
sys.path.insert(0, str(checkout))
os.environ.update(VLLM_TARGET_DEVICE="cpu", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")

from httpx import AsyncClient
from PIL import Image
import pytest
from starlette.testclient import TestClient
import torch
import vllm
from vllm.platforms import current_platform
from vllm.utils.import_utils import import_pynvml


def git(*args):
    return subprocess.check_output(["git", *args], text=True, encoding="utf-8").strip()


revision = git("rev-parse", "HEAD")
if git("status", "--porcelain", "--untracked-files=no"):
    raise SystemExit("Capture requires a clean committed source tree")
assert current_platform.is_cpu() and torch.version.cuda is None
current_platform.import_kernels()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class Capture:
    """Record successful selected cases while their existing fixtures remain alive."""

    def __init__(self):
        self.cases = []

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item):
        captures = []
        validations = []
        from vllm_omni.entrypoints.openai.tts_adapters.gepard import GepardAdapter
        validate = GepardAdapter.validate

        def record_validation(adapter, request):
            error = validate(adapter, request)
            validations.append({"input": request.input, "response_format": request.response_format, "error": error})
            return error
        sync_request = TestClient.request
        async_send = AsyncClient.send

        def record_response(response, inputs=None):
            if response.request.url.path not in {"/v1/images/edits", "/v1/images/generations", "/v1/omni/capabilities"}:
                return
            captures.append({
                "method": response.request.method,
                "path": response.request.url.path,
                "status": response.status_code,
                "request_fields": inputs,
                "response": response.json(),
            })

        def request(client, method, url, **kwargs):
            response = sync_request(client, method, url, **kwargs)
            data = dict(kwargs.get("json") or kwargs.get("data") or {})
            for name, value in tuple(data.items()):
                if isinstance(value, str) and value.startswith("data:image"):
                    data[name] = {"data_url_sha256": hashlib.sha256(value.encode()).hexdigest()}
            record_response(response, data)
            return response

        async def send(client, request, **kwargs):
            response = await async_send(client, request, **kwargs)
            if response.request.url.path == "/v1/omni/capabilities":
                await response.aread()
                record_response(response)
            return response

        with patch.object(TestClient, "request", request), patch.object(AsyncClient, "send", send), patch.object(GepardAdapter, "validate", record_validation):
            outcome = yield
        if outcome.excinfo is not None:
            return
        name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", item.name)[:100]
        identity = hashlib.sha256(item.nodeid.encode()).hexdigest()[:8]
        folder = destination / f"{name}-{identity}"
        folder.mkdir(exist_ok=True)
        write_json(folder / "http.json", captures)
        if validations:
            write_json(folder / "adapter-validation.json", validations)
        transport = item.funcargs.get("edit_image_transport")
        if transport is not None:
            requests, payload = transport
            (folder / "request-image.png").write_bytes(payload)
            write_json(folder / "download-requests.json", requests)
        client = item.funcargs.get("test_client")
        calls = None
        if client is not None:
            engine = client.app.state.engine_client
            calls = engine.generate_calls
            prompt = engine.captured_prompt
            if prompt is not None:
                for role, value in prompt.get("multi_modal_data", {}).items():
                    images = value if isinstance(value, list) else [value]
                    for number, image in enumerate(images):
                        if isinstance(image, Image.Image):
                            image.save(folder / f"handler-{role}-{number}.png")
        for number, record in enumerate(captures):
            for index, output in enumerate(record["response"].get("data", [])):
                if output.get("b64_json"):
                    data = base64.b64decode(output["b64_json"])
                    with Image.open(io.BytesIO(data)) as image:
                        image.load()
                        assert image.size == (64, 64)
                        extension = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}[image.format]
                    (folder / f"fixture-response-{number}-{index}.{extension}").write_bytes(data)
        self.cases.append({"nodeid": item.nodeid, "directory": folder.name, "result": "passed", "engine_generate_calls": calls})


capture = Capture()
selectors = [
    "tests/entrypoints/openai_api/test_image_server.py::test_image_format_discovery_preserves_actual_route_inputs",
    "tests/entrypoints/openai_api/test_serving_capabilities.py::test_gepard_format_discovery_matches_actual_adapter_validation",
    "tests/entrypoints/openai_api/test_image_server.py::test_image_edit_transports_preserve_pixels",
    "tests/entrypoints/openai_api/test_image_server.py::test_image_edit_rejects_private_addresses_before_download",
    "tests/entrypoints/openai_api/test_image_server.py::test_image_edit_urls_do_not_follow_redirects",
    "tests/entrypoints/openai_api/test_image_server.py::test_image_edit_bounds_every_remote_role_before_decode",
    "tests/entrypoints/openai_api/test_serving_capabilities.py::test_image_request_contract_preserves_model_and_route_facts",
    "tests/entrypoints/openai_api/test_serving_capabilities.py::test_h3_http_discovery_retains_known_edit_fields",
    "tests/entrypoints/openai_api/test_serving_capabilities.py::test_video_http_discovery_uses_real_handler_edit_gate",
]
with patch.object(import_pynvml(), "nvmlDeviceGetCount", return_value=0):
    import vllm_omni.platforms
    result = pytest.main([*selectors, "-q", "-m", "core_model and cpu", "--tb=short"], plugins=[capture])

manifest = {
    "repository": "vllm-project/vllm-omni",
    "revision": revision,
    "target": "f24dc8ba6d2d873b1b4c3b797d6df73a7c424c81",
    "python": platform.python_version(),
    "platform": platform.platform(),
    "packages": {name: importlib.metadata.version(name) for name in ("torch", "vllm", "fastapi", "httpx", "pillow", "pytest")},
    "boundary": "CPU/API tests with repository engine fixtures; HTTP and DNS controlled at the transport boundary; no checkpoint inference",
    "image_meaning": "request-image and handler-* are input processing evidence; fixture-response-* is encoded fixture-engine output, not model output",
    "exit_code": int(result),
    "cases": capture.cases,
}
manifest["files"] = {
    str(path.relative_to(destination)).replace(os.sep, "/"): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in sorted(destination.rglob("*")) if path.is_file()
}
assert len({case["directory"] for case in capture.cases}) == len(capture.cases)
write_json(destination / "manifest.json", manifest)
raise SystemExit(result)
