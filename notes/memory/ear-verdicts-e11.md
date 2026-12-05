---
name: ear-verdicts-e11
description: "User's listening verdicts on experiment 11 (2026-11-17) that fixed the final DDSP model, and the turn to a neural vocoder stage"
metadata:
  node_type: memory
  type: project
  originSessionId: 6701c18f-b230-4c31-983d-9e49a9f1bfec
  modified: 2026-11-18T03:41:06.550Z
---

Ear verdicts on experiment 11 (pages 4-5, given 2026-11-17 evening):
- Attention models sound better (dynamics). Favourite: M1 + timbre 32 + per-note attack + room floor + attention that
  looks ahead + contact + adv (T4adv). The contact stem alone sounds like "violent wind", but the mix has the least
  wind/noise of all, and 176 (historically the windiest) is quiet. User is unsure whether to call it wind.
- Non-adversarial network variants on M1: about the same.
- Recording in every part: on M2 the body stem's timbre changes, so it works; 32-dim embedding makes 176's strums richer.
- Strings sound fine on M1 (earlier dislike came from M2) -> keep strings with M1. Dislike may have been taste.
- User does NOT want the guitar's stiffness measured from recordings; wants it from the learned embedding.
- Final DDSP model (queued 2026-11-17 22:40, analysis/results/queue_final): the above + strings + rec_all + rec_dim 32,
  two versions: rec_b "none" (shared per-string table) and "learned" (per-string shift from the embedding).

Then the thesis turns to a neural vocoder that refines the DDSP output (plan for approval: see [[vocoder-stage]]).

**Why:** user judges by ear; loss differences < 0.05 are ties. **How to apply:** final DDSP = queue_final runs;
see [[ear-verdicts-e10]], [[listening-pages]].
