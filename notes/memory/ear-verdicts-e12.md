---
name: ear-verdicts-e12
description: User's ear on the vocoder stage (pages 6-8) - V2 best; FINAL SYSTEM (page 8, 2026-12-03) = first 100-rec DDSP + adv -> V2 + DDSP recording embedding; contact is a catch-all noise filter
metadata:
  type: project
---

Page 6 verdicts (2026-11-19): V1 and V2 by far the best, first real-sounding results (room acoustics); favourite V2.
Mel refiners (flow, diffusion) "very ugly". Real-audio-only vocoders let the DDSP's wind through. Favourite DDSP by ear
is now the final DDSP "Final · rigidez aprendida + adv" (structured_v12_final_learnedB_noise_strongD_rise), no longer
M1 + timbre 32 + adv; still, the user asked to train V2 on M1 + timbre 32 + adv pairs because KAD prefers it (v2_fav20).
44.1 kHz: hard to tell from 24 kHz (only 276_jw1wc clearly better). DECIDED 2026-11-19: drop 44.1 kHz from the main
line (stay at 24 kHz); report phase 5 as tried-and-not-worth-it.
The user suspected the "contact" part (sounds like noise): removing it from the trained model makes KAD worse, but
the final retrained WITHOUT contact (structured_v13_final_nocontact + adv) is far more real by KAD (1.98 vs 3.22): the
hunch was right. Ear verdict on it pending (on page 7 since 2026-11-19 evening).
Page 7 verdicts (2026-11-19, listened in blind mode): V2 > S; strings-only V2 ties full V2 but has artifacts (023 ~6 s,
176 after strums) -> keep full V2; V2 on the old favourite not better (agreed); 100 recordings: same sound plus
glitches (out-of-tune spots, a beep) -> 20-recording pairs stay; attention-ahead + adv (lowest KAD) too windy; still
prefers the final DDSP; T4adv close but harmonic ticks (306) and an artifact (276).
Page 8 verdicts (2026-12-03): FINAL SYSTEM = "100 grabaciones + adv -> V2 + embedding del DDSP" (first 100-rec DDSP,
12000+3000 steps; KAD 1.08, also best in the 14-listener test on hiss/odd sounds/preferred). 5x DDSP alone: best timbre
(strings/attack/body isolated) but some wind; first 100-rec DDSP is the cleanest; 276/023 glitches persist in 5x but barely
audible, no vocoder version has them. Only the vocoder gives the sense of a room. V2 on 5x (with/without embedding) not better
than Final + adv -> V2. 20-rec embedding: sounds the same, kept (loss+KAD improve). V2 on Final sin contacto = V2 on Final.
"Contacto" is just another catch-all filtered noise in every model, not finger contact; kept because it improved the
scores, no time to redo. Future work the user wants: model the room/reverb better (failed because too simple) and stay
open to a DDSP as good as the vocoder.
The user dislikes being shown scores before listening ("knowing the scores is blinding me"): pages have a blind mode.

**Why:** the ear agrees with KAD on vocoders, so KAD stays the selection metric; the ear disagrees on DDSPs.
**How to apply:** compare new vocoders against V2; present KAD and ear side by side; no more 44.1 kHz work. See [[vocoder-metric-kad]], [[vocoder-stage]], [[ear-verdicts-e11]].
