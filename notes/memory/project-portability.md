---
name: project-portability
description: "Moving off the university PC (last day 2026-12-04) - weights on the Hub, setup scripts, notes in the repo, and the rules for the later public thesis repo"
metadata:
  node_type: memory
  type: project
  originSessionId: 6701c18f-b230-4c31-983d-9e49a9f1bfec
  modified: 2026-12-05T00:30:20.157Z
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
- kadtk env pitfall: tensorflow and tensorflow-cpu (both in the freeze) write the same files; a parallel uv install
  mixes them (import fails, undefined symbol), so setup_external.sh reinstalls tensorflow alone afterwards.
- Verified 2026-12-04 in fresh clones following README only: prepare_gaps reproduces the note lists bit for bit
  (22 s), weights + caches pass checksums, the final system re-renders the 5 excerpts (DDSP ~170 dB SNR vs the
  originals, vocoder ~85 dB: GPU noise), guitar-vst renders demo/arpeggios.mid (103 dB).
- README.md has the new-machine setup. GAPS is re-downloaded from the Hub (xavriley/GAPS), not stored.
- These notes are copied to notes/memory/ in the code repo and loaded by CLAUDE.md.

The code repo (andyy2024-tesis/tesis-pc-2) stays PRIVATE, for the user's own development. A separate PUBLIC repo will
be made later only for the thesis, from this one: with a fresh history (a plain clone would carry the notes in old
commits), without notes/ and CLAUDE.md, and with other private things scrubbed (queue scripts with the university
PC's paths, anything personal). Its URL then fills the \pendiente in Appendix D ([[thesis-writing]]).
DONE 2026-12-04: public repo github.com/andyy2024-tesis/sintesis-guitarra, one commit by andyy2024 with the noreply
email 123503544+andyy2024@users.noreply.github.com, no Claude trailers (user's explicit wish). Built by
scripts/export_public/export.sh <checkout> from the private HEAD (drops notes/, CLAUDE.md, queue_*, claude.ai listening
pages, slide videos/deck sources, uwu.ipynb, make_listen_pages.py; keeps the per-model audio excerpts that Appendix D
promises; scrubs the uni PC's paths; fails on any 'claude' left), plus its own README, MIT LICENSE, CITATION.cff.
Lab notebooks were reworded in the private repo too ('by ear', never 'the user'): keep writing them that way.
Later public updates: re-run export.sh into a checkout of the public repo and commit normally (no history rewrite).
The HF model card (scripts/hf_model_card.md) links to the public repo and has the BibTeX.

**Why:** the user can't come back to this machine. **How to apply:** new weights -> add to scripts/weights.py and
upload; never put notes or secrets in the public repo; the Neon URL is never committed ([[listening-test]]).
