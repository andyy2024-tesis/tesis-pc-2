---
name: vocoder-metric-kad
description: "User decision 2026-11-18 - rank vocoder/realism versions by KAD, not the spectral loss (MSS) and not FAD"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 6701c18f-b230-4c31-983d-9e49a9f1bfec
  modified: 2026-11-18T16:09:05.360Z
---

Rank vocoder versions (and any realism comparison) by KAD (Kernel Audio Distance), not by MSS; do not use FAD.

**Why:** the user pointed out MSS is ill-suited to vocoders (identical MSS, different realism) and, after reading up,
chose KAD over FAD (FAD is biased at small N). Confirmed in our data: mel refiners tied by MSS were the least real by
KAD; the pretrained vocoder, worse by MSS, was much closer to real by KAD.

**How to apply:** analysis/e12_kad_clips.py (85 held-out windows per version) then
external/kadtk/.venv/bin/python analysis/e12_kad.py <versions> (PANNs Wavegram-LogMel + EnCodec, paired reference =
same real windows, bootstrap intervals; a difference counts only if its 95% interval excludes 0). Keep MSS only as a
sanity check; the user's ear stays the final judge. See [[vocoder-stage]], [[ear-verdicts-e11]].
