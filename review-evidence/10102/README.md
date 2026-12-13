# S2 capability and image-input evidence

Source: `e289a7526989775cc2162da315341fce236ab06c`.
Target / comparison base: `f24dc8ba6d2d873b1b4c3b797d6df73a7c424c81`.

These artifacts verify capability responses, image-input transport, validation
and decoding. They use the repository's CPU/API engine fixtures. Images named
`request-image.png` and `handler-*.png` show the actual supplied and decoded inputs;
`fixture-response-*.png` is encoded fixture-engine output. They do not establish
checkpoint generation quality. Model computation is unchanged by this PR.

## Results

- Final affected suites: 2,997 passed, 16 failed, 1 existing xfail, 1 deselected.
- All 16 failures reproduced on the unmodified target in the same CPU/offline
  environment: ten attempted unavailable model-path resolution, and six required
  a platform-specific worker class. Their failures remain recorded as failures.
- Declaration/config/request-constraint follow-up: 1,166 passed.
- Evidence capture reruns 57 cases with their original assertions. Each case has
  the HTTP response and, where applicable, source images, handler inputs, download
  requests and generation-call count. The capture manifest records environment,
  source revision, case IDs and file hashes.
- Official full-diff hooks pass except mypy: 48 diagnostics, all reproduced on the
  target (49 there), with no added diagnostics. The two added declarations and
  their regression file pass every applicable hook.
- The comment-only cleanup preserves Python ASTs and type directives across all
  25 affected files. The complete PR adds no explanatory Python comments.

## Artifact guide

- [Capture manifest](captures/manifest.json): start with the six
  `test_image_edit_transports_preserve_pixels` cases. URL, data URL and upload
  inputs retain pixels, dimensions and the existing RGB/mask-channel behavior.
- Private-address cases return 400 with zero outbound requests and zero engine
  calls. Redirect cases contact only the original host. Size-limit cases cover
  both Content-Length and streaming responses before remote-image decoding.
- Capability captures include Flux2 Klein, ZImage, H3 task configurations,
  Wan I2V, VACE and SeedVR2. They are real serialized application responses with
  initialized-engine fixtures; generation is prohibited by the underlying tests.
- [Final regression log](logs/final-regression.log) and
  [target reproduction](logs/baseline-failures.log) preserve the failures.
- [Type-check comparison](typecheck-comparison.json) compares path, diagnostic
  and multiplicity; source line numbers are ignored because the diff shifts them.
- `logs/red-loopback.log` records the initial four failing route regressions on
  `d80a940fb` with the test patch applied, before the downloader repair.

Log substitutions only replace local checkout and environment path prefixes with
`<HEAD_CHECKOUT>`, `<BASE_CHECKOUT>`, `<VALIDATION_WORKSPACE>` and `<CPU_ENV_ROOT>`.
Assertions, diagnostic messages and test results are unchanged.

## Reproduction

Use the repository's test dependencies with Python 3.12.13, official vLLM 0.35.0
CPU and PyTorch 2.14.0+cpu. The capture manifest contains the additional package
versions. On this GPU-visible WSL host the runner replaces NVML's device count;
the framework and Omni platform resolver remain the production modules.

From this evidence directory, with a clean source checkout at the revision above:

```bash
export VLLM_TARGET_DEVICE=cpu HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mapfile -t suites < suites.txt
python run_cpu_tests.py "$SOURCE_CHECKOUT" "${suites[@]}" -q -m cpu --tb=short
python capture_evidence.py "$SOURCE_CHECKOUT" "$NEW_OUTPUT_DIRECTORY"

cd "$SOURCE_CHECKOUT"
mapfile -t changed < <(git diff --no-renames --name-only --diff-filter=ACM f24dc8ba6 HEAD)
pre-commit run --show-diff-on-failure --files "${changed[@]}"
```

For the target reproduction, run the IDs in `baseline-failures.txt` against a
clean checkout of `f24dc8ba6` using the same CPU runner and environment.
