---
name: vocoder-stage
description: "Experiment 12 (approved 2026-11-17) - neural vocoder refining the DDSP output; phases, scripts, where things live"
metadata:
  node_type: memory
  type: project
  originSessionId: 6701c18f-b230-4c31-983d-9e49a9f1bfec
  modified: 2026-11-18T08:20:00.000Z
---

User turned the thesis (2026-11-17) to DDSP + neural vocoder refinement: realism only, inference speed irrelevant.
Plan approved in full (analysis/E12_vocoder_plan.md), incl. V3b flow, stems input S and the optional 44.1 kHz phase:
1 ceilings (pretrained BigVGAN-v2 24k/44k + DisCoder, no training); 2 fine-tune BigVGAN-v2 24k on real GAPS audio
(270 train-split recordings, never the last 15% of the 20 eval recordings); 3 V1 mel-of-DDSP, V2 + DDSP waveform
injected NSF-style, V3 shallow diffusion on mel + V3b flow from DDSP (vocoded by phase-2 BigVGAN); 4 simple (harmonic
stem only) vs full on the winner; 5 44.1 kHz output. Added from the user's question: a DDSP on 100 recordings
(analysis/results/e12_more_ids.txt) for ~7x more pairs; V1 trained on 20- vs 100-recording pairs.

Code: scripts/e12_vocoder.py (phase 2/V1/V2/S), scripts/e12_diffusion.py (V3/V3b), scripts/e12_render_ddsp.py (pairs ->
analysis/results/e12/renders/), analysis/e12_vocode.py + e12_discoder.py (phase 1); BigVGAN/DisCoder code + checkpoints in
external/ (gitignored; DisCoder has its own venv). Results in analysis/E12_findings.md, runs in analysis/results/e12/.

**Why:** DDSP's inductive bias caps realism; the vocoder should refine, not relearn harmonics. **How to apply:** keep
the same 85 held-out windows + MSS loss for comparability; listening pages need per-model "parts" (DDSP input / output /
what the vocoder added). See [[ear-verdicts-e11]], [[listening-stems]].

Queue (analysis/results/queue_final/; status lines in status.txt, which holds OLD lines from earlier attempts: wait on
a new line count or a run's own files, never a plain grep; never edit a running .sh, append only). The university PC could be
rebooted under us (happened 2026-11-18 21:24): check `uptime` + status.txt; the vocoder has no exact resume.
As of 2026-11-19 11:30 the queue is empty (GPU idle). Best result: V2 on the final DDSP (PANNs 1.35, user's ear
favourite). Done and on page 7: S, phase 4 (strings-only V2 ties V2 by KAD), 44.1 kHz (dropped by the user), V1-100
(worse by KAD), V2 on M1 + timbre 32 + adv (not better), the DDSP chain by KAD. Open: which piece of the final DDSP
lowers its KAD (answered: contact; final without contact 1.98, user still prefers the final by ear), page-7 ear feedback (done).
Queue of 19-22 nov done (results in analysis/E12_findings.md, page 8): the 100-recording DDSP at 5x (20000 + 15000)
is PANNs 1.23 alone (final 3.22); V2 + DDSP's own embedding (frozen, the pick) on its pairs 1.20, without 1.73;
V2 + embedding on the first 100-recording pairs 1.08 (lowest); embedding ties on 20 recordings. Awaiting the user's ear.
Winner by KAD ([[vocoder-metric-kad]]); the user's ear can override. The user was
given a listening guide (page 6 "medir-realismo" first: favourite vs T4adv vs final DDSP as vocoder input; vocoder
ranking; ceiling; 44.1 kHz) and has not answered yet.
