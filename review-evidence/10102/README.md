# S2 capability and image-input evidence

Current source: `7472fb20be05dc595d4b41f45ff6bad928491991`.
Previous source: `e289a7526989775cc2162da315341fce236ab06c`.
Comparison/test baseline: `f24dc8ba6d2d873b1b4c3b797d6df73a7c424c81`.
Review target: `883c8dcc7784553c6ed808c144f88a7441b2a33f`.

These artifacts verify capability responses, image-input handling, validation and
encoding with the repository's CPU/API engine fixtures. `request-image.png` and
`handler-*` contain actual supplied and decoded inputs; `fixture-response-*`
contains encoded fixture output. They do not establish checkpoint output quality.

## Current candidate

- [Committed regression](optimized/logs/optimized-committed-regression.log):
  1,548 passed, 1 existing xfail across the seven affected files.
- [Official checks](optimized/logs/optimized-hooks-final.log): all applicable
  hooks pass for the eight files changed in the two optimization commits,
  including mypy. Files outside that revision range retain the earlier results below.
- [Format regressions before repair](optimized/logs/format-red.log): 11 failures,
  13 passes on `e289a7526` with the new tests applied. Ten image cases reached
  HTTP 200 and decoded correctly but contradicted the declared enum. Gepard
  validation rejected Opus while discovery advertised it. After repair the 24
  new cases and 38 existing Gepard cases pass (62 total).
- [Metadata comparison](optimized/metadata-parity.json): all 107 registered
  metadata entries serialize identically before/after consolidation. This checks
  declarations and non-capability fields. Two route-mutation regressions verify
  shared declarations remain unchanged after modifying one response.
- [Fixture migration](optimized/mock-migration-parity.json): both files retain
  their test logic after replacing direct unittest mocks with pytest's fixture.
- [Current captures](optimized/captures/manifest.json): 81 passing cases include
  the 24 format cases and the 57 earlier input/route cases. Image outputs are
  decoded and saved with their actual PNG, JPEG or WebP extension. Gepard cases
  include the unchanged adapter validation result.

## Preserved earlier results

The root `logs/` and `captures/` describe `e289a7526`, before the two optimization
commits. They have not been relabeled as executions on the current candidate.

- Broader affected suites: 2,997 passed, 16 failed, 1 existing xfail, 1 deselected.
  All 16 failures reproduce on unmodified `f24dc8ba6` in the same environment:
  ten offline model-path failures and six platform-worker initialization failures.
- Full-diff hooks pass except 48 mypy diagnostics, all reproduced on that baseline
  (49 there). [Comparison](typecheck-comparison.json) retains every diagnostic.
- Original 57 capture cases cover uploads, data URLs, four remote image roles,
  allow-lists, private addresses, redirects, byte limits, pixels and mask channels;
  Flux2 Klein/ZImage declarations; H3 task modes; Wan, VACE and SeedVR2 restrictions.
- `logs/red-loopback.log` records the original downloader rejection regression
  on `d80a940fb` with the new tests applied. `comment-semantics.json` records the
  prior AST-preserving comment cleanup. The current comment audit remains empty.

## Reproduction

Use Python 3.12.13, official vLLM 0.35.0 CPU and PyTorch 2.14.0+cpu with the
repository test dependencies. Capture manifests pin additional package versions.
On this GPU-visible WSL host only NVML's device count is replaced for CPU selection.
The framework, application, routes and input processors are real modules; model
engines and HTTP/DNS transports use the existing test fixtures.

From this evidence directory, with a clean source checkout at the current source:

```bash
export VLLM_TARGET_DEVICE=cpu HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mapfile -t suites < optimized/suites.txt
python run_cpu_tests.py "$SOURCE_CHECKOUT" "${suites[@]}" -q -m cpu --tb=short
python optimized/capture_evidence.py "$SOURCE_CHECKOUT" "$NEW_OUTPUT_DIRECTORY"
python optimized/snapshot_metadata.py "$SOURCE_CHECKOUT" "$METADATA_OUTPUT"
mapfile -t changed < optimized/hook-files.txt
cd "$SOURCE_CHECKOUT"
pre-commit run --show-diff-on-failure --files "${changed[@]}"
```

For previous full-suite results, use `e289a7526` and root `suites.txt`. For baseline
reproduction, use `f24dc8ba6` and `baseline-failures.txt` in the same environment.
Metadata snapshots compare `4303f8294` and `7472fb20b` (the consolidation only).

Logs replace only local checkout/environment path prefixes with `<HEAD_CHECKOUT>`,
`<BASE_CHECKOUT>`, `<VALIDATION_WORKSPACE>` and `<CPU_ENV_ROOT>`. Results and
diagnostics are unchanged. `artifact-index.json` covers the committed artifact bytes.
