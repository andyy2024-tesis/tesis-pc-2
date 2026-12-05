---
name: thesis-guitar-ddsp
description: Thesis goal and constraints — guitar-specific DDSP replacing plain harmonic+noise with structured acoustic components
metadata:
  node_type: memory
  type: project
  originSessionId: 6701c18f-b230-4c31-983d-9e49a9f1bfec
  modified: 2026-10-13T18:19:23.342Z
---

User's thesis (repo ~/Documentos/tesis, PyTorch 2.6 + RTX 4090, uv project): build a DDSP model specifically for guitar by replacing the "harmonic + blind residual noise" core with explicit models of known acoustic phenomena (inharmonicity, pluck transient, decay, body, etc.), keeping a small residual noise for leftovers.

Decisions (2026-10-13): acoustic guitar; monophonic first; goal = best audio fidelity (sound like a real guitar); dataset = GAPS (nylon classical guitar, YouTube audio, score-aligned MIDI + MusicXML tabs, polyphonic, ~14h, 300 recordings). Reference papers given: DDSP (Engel 2020), DDSP-Piano (Renault et al. DAFx 2022), Jonason et al. 2023 (arXiv 2309.07658, string-wise polyphonic guitar DDSP on GuitarSet).

**Why:** user is time-constrained — design first, only short experiments, no heavy training yet.
**How to apply:** favor cheap validation (analysis-by-synthesis on single notes, small subsets) over long training runs.

Progress (2026-10-23): step 0 data pipeline done (`scripts/prepare_gaps.py` -> `data/processed/sr24000`, dev SR 24 kHz);
step 1 single-note experiment done (`analysis/E1_findings.md`); step 2 one-piece fit + body/transient follow-up done (`analysis/E2_findings.md`); step 3 GuitarSet done (`analysis/E3_findings.md`): use direct per-note loudness from the mix as network input. Step 4 v1 done (`analysis/E4_findings.md`): structured = DDSP on held-out; low end worse (pluck-excited body response missing). Round 2 done: body pluck response cuts noise share 7.5 dB and fixes low end; without catch-all noise structured loses nothing while DDSP degrades (strongest thesis evidence). User: all samples sound equally bad. Round 3: reverb added (no metric gain); per-recording tables + 10x lr fixed settings (best loss 6.22). User says 023 good, 176/276/277 sound like cheap MIDI. Round 4 (2026-10-27): per-voice loudness+pitch tracks from audio (resynthesis) -> best model structured+body+audio loss 5.87 (ddsp+audio 6.06); recording gap remains (176 6.86 vs 023 5.36). User: audio feats made everything better but 176 still MIDI-like + wind noise = catch-all noise (loss cheating). Exp 6 (`analysis/E6_findings.md`): adversarial fine-tuning; with noise kept wind got louder; noise removed + stronger discriminator -> no wind, no MIDI feel, 306 realistic, but flapping + unpolished harmonics. Exp 7 mel loss: does NOT remove wind (more noise); mel+no-noise clean candidate. Exp 6b (2026-10-27): user ranks adversarial best by ear on all 5 (metrics disagree; listening decides); mel no-noise harmonics bad, noise seems to help harmonics. Restarted adversarial 9000 steps with full checkpoints + clips every 2000: loss plateau, flapping lower after 6000 but 176 still high. User rejected note-gated noise; keep noise as is for now. Agreed order after: 48 kHz, then real strings from tablature. Plan order agreed with user: 0 data, 1 one-note fits,
2 one-piece polyphonic fit (per-note loudness from the mix), 3 GuitarSet check of per-note loudness, 4 small model.
