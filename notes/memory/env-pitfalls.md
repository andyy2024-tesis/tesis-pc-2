---
name: env-pitfalls
description: "Python env gotchas in the thesis repo — numba 0.68 segfaults, torch not declared in pyproject"
metadata:
  node_type: memory
  type: project
  originSessionId: 6701c18f-b230-4c31-983d-9e49a9f1bfec
  modified: 2026-10-23T16:44:04.135Z
---

- numba 0.68 (llvmlite 0.50) segfaulted inside gufuncs on the university PC (librosa onset_detect, estimate_tuning, chroma_cqt). Downgraded to numba 0.61.2 via `uv pip install` on 2026-10-23; that fixed it.
- Since 2026-10-23 all deps are declared in pyproject.toml (torch/torchaudio 2.6.0 from an explicit `pytorch-cu124` uv index, numba pinned to 0.61.2). Add new deps with `uv add`, never `uv pip install` (a later `uv sync` would remove them).

**Why:** numba pin is required for librosa to work; the explicit index keeps the CUDA build of torch.
**How to apply:** run things with `uv run python ...`; if adding a torch-family package, route it through the `pytorch-cu124` index.

GAPS lives in `data/GAPS` (gitignored); audit findings in `analysis/GAPS_audit_findings.md`. See [[thesis-guitar-ddsp]].
