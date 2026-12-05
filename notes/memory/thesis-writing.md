---
name: thesis-writing
description: Thesis document (tesis-doc-2): experiments 10-12 in; page-8 verdict and final system filled 2026-12-03; only the repo URL is still \pendiente
metadata:
  node_type: memory
  type: project
  originSessionId: 6701c18f-b230-4c31-983d-9e49a9f1bfec
  modified: 2026-11-24T00:30:45.491Z
---

2026-11-23: experiments are over (user's deadline); the user asked to write the thesis itself (not a separate article)
in ~/Documentos/tesis-doc-2 (LaTeX, Spanish; never compile). The 7 Nov draft stopped at experiment 9; now every chapter,
the abstract (ES/EN), glossary, bibliography (+17 refs, verified) and appendices A-C cover experiments 10-12 (ataque
por nota, contacto, cuerdas de la tablatura, redes, grabación en todo, Final + adv, vocoder V1/V2/S/V3/V3b, KAD, solo
cuerdas, 44.1 kHz, 100 grabaciones + training-length lesson, vector de grabación) plus H4 (vocoder) and figure
figuras/kad-versiones.pdf (analysis/fig_kad.py in the code repo).

2026-12-03: page-8 verdict and final system filled everywhere (commit b8c7671): new ch5 paragraph sec:sistema-final,
ch6 sec:res-ultima-escucha, contact = catch-all noise filter (ch5, ch6, ch7 limitation), future work "la sala dentro del
sintetizador" + "un sintetizador sin vocoder". Naming: \modelo{Final · 100 grabaciones} in ch6/ch7 = the 5x model; the
final system's synth is "el primer modelo de 100 grabaciones". Apéndice D filled 2026-12-04 (public repo URL + weights on Hugging Face); no \pendiente left. All 8 figures are in (2026-11-23), 11pt single
column, impersonal voice ([[thesis-style]]).

Names in the thesis follow the listening-page catalog, except: embedding -> "vector de la grabación" ("vector del
sintetizador" / "tabla nueva"); the final DDSP is \modelo{Final + adv}; "+ fondo medido"; "+ adv · sin agudos" = rise
penalty. KAD numbers for DDSPs use the window-by-window renders (Final + adv 3.22, vs unseen 6.57).

**Why:** the user wants to finish the thesis; page 8 is the only open experimental input.
**How to apply:** verdicts live in [[ear-verdicts-e12]]; when the repo URL exists, fill apéndice D; commit+push both repos ([[always-commit-push]]). See [[training-length]], [[vocoder-stage]].
