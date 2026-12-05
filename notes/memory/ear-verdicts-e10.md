---
name: ear-verdicts-e10
description: "User's listening verdicts after experiment 10 (2026-11-17) that set the final-model direction: attention, no strings timbre, keep per-note attack"
metadata:
  node_type: memory
  type: project
  originSessionId: 6701c18f-b230-4c31-983d-9e49a9f1bfec
  modified: 2026-11-17T06:17:09.916Z
---

User's ear verdicts on experiment 10 (given 2026-11-17 ~00:40), which drive experiment 11 (final model):
- Windowed attention beats GRU/LSTM/biLSTM by ear (cleaner dynamics and harmonics) even with worse loss; weaker on strums
  (biLSTM won sample 277). User suspects the loss penalizes attention for modeling wind.
- Strings (tab voices + per-string stiffness) sound "synthetic / robotic, like a cheap MIDI keyboard", esp. low strings;
  user thinks stiffness gives color. Adv improves strings timbre but user still prefers no strings.
- Favourite still M1 + timbre 32 + adv (e6/structured_v9_base_t32_noise_strongD).
- Per-note attack must stay ON: it is the part that should play the attack (structure over loss) — user disagreed with
  dropping it for M2.
- Rise penalty removed most harmonic ticks; user agrees fast high events deserve a dedicated (contact) part.
- Room background (floor): inaudible to the user; kept because the noise stem becomes room tone only.
- Different guitars per recording: user wants guitar identity (embedding) to reach timbre physics, not an average.

**Why:** the user judges fidelity by ear; loss differences < 0.05 are ties.
**How to apply:** pick final candidates by these verdicts, always keep the favourite as the reference in listening
comparisons. See [[listening-pages]], [[thesis-guitar-ddsp]].
