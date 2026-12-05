---
name: listening-stems
description: Listening page sections must offer each synth part's audio (stems), hidden until the model label is clicked
metadata:
  type: feedback
---

Every listening-page section, from section 18 on, needs per-part audio for each model: harmonics/strings, body, burst/attack, click, floor, catch-all noise, and so on, covering only the parts that model has. By default only the main mix shows; clicking a model's label reveals its stems. The other player rules still apply (see [[audio-player-prefs]]).

**Why:** The user can tell by ear what each part is learning and point to which part causes an artifact. That works better than giving timestamps. Asked for on 2026-11-16.

**How to apply:** When building a new section, render the stems from the model's `parts` dict, not just the mix.
