---
name: listening-pages
description: The listening page is split over several artifacts (511-file limit per version); where each section lives and how to add one
metadata:
  node_type: memory
  type: reference
  originSessionId: 6701c18f-b230-4c31-983d-9e49a9f1bfec
  modified: 2026-11-16T09:36:35.367Z
---

One artifact version holds at most 511 files, so the listening page (analysis/results/slides/listen/index.html) is split.
All pages are built from index.html: each section has `page: N` (default 1); `analysis/make_listen_pages.py N...` writes
listen/pagina<N>.html (PAGE_NO = N) and files_pagina<N>.json (the audio it plays). Page links live in the PAGES constant.

- Page 1, sections 1-18: https://claude.ai/artifact/8AJSUqLvQbAw55TdxwdRcm (full: ~470 files, add nothing more)
- Page 2, attack vs noise (experiment 10, 2026-11-16): https://claude.ai/artifact/CharViVv9YEoxmrz9mNHuv
- Page 3, networks / strings / contact (experiment 10): https://claude.ai/artifact/XT2s6ociQR3JRjnnbYRhN3
- Page 4, final model (experiment 11, night 16-17 nov): https://claude.ai/artifact/SmuPfsweBXG75LvPGFBetH
  (final adversarial candidates next to the favourite; the network on M1)
- Page 5, recording everywhere + why strings sound synthetic (experiment 11): https://claude.ai/artifact/37Z5fVpAbbxZUzh2UmfWvE
- Page 6, final DDSP + vocoders (experiment 12, night 17-18 nov): https://claude.ai/artifact/6du45ZyZdAEwrmTRSJWDrM
  (all pages republished 2026-11-18 so every page menu links page 6; republish an old page = its HTML with `url`)
- Page 7, vocoder S / strings-only (phase 4) / 44.1 kHz tuned (experiment 12, 18 nov): https://claude.ai/artifact/Xn6aRm7e9LBrMGokQNDeM3
  (205 files; page 6 menu links it, pages 1-5 menus not yet republished)
- Page 8, 100 recordings at 5x + vocoder recording embedding + V2 on no-contact (22 nov): https://claude.ai/artifact/TqUHf3qeUmGeSpuSN1gQs8
  (300 files, published in two batches by recording; page 7 menu links it)

Vocoder versions (experiment 12): catalog entries in build_listening_catalog.VOC (key = wav label, src = input),
loss from analysis/results/e12_voc_metrics.json (analysis/e12_voc_metrics.py); media + parts with
analysis/e12_listen_media.py (encodes at the file's own rate, so 44.1 kHz works; parts entrada / anadido / quitado
from spectrogram magnitude differences, because vocoders keep timing but not waveform phase).

Adding models: render_slide_audio.py run + run:nonoise, add to VERSIONS in make_listening_media.py and run it with
`--only <keys>` (keeps the shared gain), render_stems.py, build_listening_catalog.py, add the section, then
make_listen_pages.py and publish only the new files (at most 255 files per publish call: split by recording, same
file_path keeps the URL). Every section needs stems: [[listening-stems]].
