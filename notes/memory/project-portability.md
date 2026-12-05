---
name: project-portability
description: "Moving off the university PC (last day 2026-12-04) - weights on the Hub, setup scripts, notes in the repo, and the rules for the later public thesis repo"
metadata:
  node_type: memory
  type: project
  originSessionId: 6701c18f-b230-4c31-983d-9e49a9f1bfec
  modified: 2026-12-05T00:18:34.807Z
---

The user lost access to the university PC after 2026-12-04 (defense done that day) and keeps developing elsewhere.
Everything needed is in git or on the Hugging Face Hub (account andyy2024):
- Weights: public model repo andyy2024/sintesis-guitarra (6.08 GB, 166 files, MIT like GAPS and BigVGAN): all
  e2/e4/e6 DDSP checkpoints, e12 v2_recddsp100 (generator + last.pt), v2_inject20 generator, p2_real/last.pt, and
  guitar-vst runs/net, net_attn, net_mlp_long. The 13 experimental vocoders were left out (user's choice; their audio
  is on listening pages 6-8).
- Caches: private dataset repo andyy2024/sintesis-guitarra-cache: data/processed/sr24000 without audio/.
- scripts/weights.py fetch [--caches] / upload; scripts/weights_manifest.json has size + SHA-256 per file.
- scripts/setup_external.sh: BigVGAN at 7d2b454, NVIDIA's 24 kHz checkpoint, kadtk 1.1.0 env (CPU torch, pinned
  freeze in scripts/external/, minus its stray `from turtle import st`); --all adds 44.1 kHz and DisCoder.
- README.md has the new-machine setup. GAPS is re-downloaded from the Hub (xavriley/GAPS), not stored.
- These notes are copied to notes/memory/ in the code repo and loaded by CLAUDE.md.

The code repo (andyy2024-tesis/tesis-pc-2) stays PRIVATE, for the user's own development. A separate PUBLIC repo will
be made later only for the thesis, from this one: with a fresh history (a plain clone would carry the notes in old
commits), without notes/ and CLAUDE.md, and with other private things scrubbed (queue scripts with the university
PC's paths, anything personal). Its URL then fills the \pendiente in Appendix D ([[thesis-writing]]).

**Why:** the user can't come back to this machine. **How to apply:** new weights -> add to scripts/weights.py and
upload; never put notes or secrets in the public repo; the Neon URL is never committed ([[listening-test]]).
