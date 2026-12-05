---
name: training-length
description: Never conclude "more data doesn't help" unless training per recording is matched; a loss plateau is not a realism plateau
metadata:
  type: feedback
---

When comparing datasets of different size, give the bigger one the same training per recording (steps scale with the
number of recordings, in every phase, adversarial included) before concluding anything. Don't cut a run short because
the held-out loss looks flat: check realism (KAD) and the ear.

**Why:** 2026-11-22: the 100-recording DDSP at 12000 + 3000 steps sounded no better than 20 recordings (KAD 3.26 vs
3.22) and I told the user more data didn't help. At 20000 + 15000 (equal per recording) it reached KAD 1.23, as real as
the best vocoder. The user: "i think is kinda your fault for saying more data did not improve the model but not
training for long enough". I had picked 12000 from E9's loss plateau.

**How to apply:** in proposals, state the training per recording of each arm; flag any comparison where it differs.
See [[vocoder-metric-kad]].
