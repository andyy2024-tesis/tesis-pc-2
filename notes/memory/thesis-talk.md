---
name: thesis-talk
description: "10-min thesis defense deck (Slides artifact, poster colors) - URL, slide plan, open items"
metadata:
  node_type: memory
  type: project
  originSessionId: 6701c18f-b230-4c31-983d-9e49a9f1bfec
  modified: 2026-12-03T05:16:13.527Z
---

Thesis talk deck built 2026-12-03 as a Slides artifact: https://claude.ai/artifact/W2pv9aftg37MGHQ8YVRAwp
(slug eb1a4b5e-2cea-43f5-9fe6-56f7bf29f5cf). 16 slides, Spanish, poster palette (gold #DBC965, blue #285688,
cream #F5F1D8, Lato), poster header banner on the cover. Order: cover, síntesis (44 100 números), DDSP (H + N with a
colander), estado del arte (Jonason 2024, Renault 2022 first pages), propuesta (H+N → H+C+A+D+S+N, click step),
GAPS, en números, ruido se roba el ataque, ruido = andamio, timbre del ataque, cementerio, sistema final (+ vocoder
click step), KAD, prueba a ciegas, cómo suena 306 (one video: real → DDSP → sistema final, listening-test clips,
spectrogram rows + playhead), demo (+ small tag: last-minute generative MIDI→parameters model), lo que sigue (sala dentro del sintetizador → ¿sin vocoder?), gracias.
Speaker notes in each slide. 2026-12-03: final system (100 grab. + V2 + vector) on the diagram, KAD (1.08 bar) and
listening slides; contact-as-noise-filter only in speaker notes.

Demo video done 2026-12-03 (slide 15, starts on a click, sound on): guitar-vst demo/demo_reaper.mp4, re-record with
demo/record_demo.sh (REAPER full screen + GStreamer; REAPER audio mode 3 = PulseAudio into a private null sink; no
h264parse/ffmpeg on the system, ffmpeg via uv --with imageio-ffmpeg). Re-recorded same day: two scenes, 450 px tracks;
the live capture had clicks every 1.5 s (user heard "mic taps"), so the sound is rebuilt from the render WAVs aligned by
cross-correlation (demo/build_demo_video.py). Open: "6 semanas" comes from file dates (23 Oct–1 Dec) and "190+ h de GPU"
from training logs: the user may correct them. DDSP has no KAD measurement, so the KAD slide starts at Final.
Slide 2 picture redone 2026-12-03 at the user's request (old one: barcode-looking wave + big zoom wedge): two
stacked panels, "Lejos · 1,5 s" solid peak envelope (GAPS 344_-M1wc from 3.55 s, 44.1 kHz) and "De cerca · 1,5 ms"
66 gold dots, a thin gold line on the top marks the zoom spot; no wedge.
Slide 5 (propuesta) redone same day: user was angry the contact part was labelled "dedo" (it never models the
finger; the thesis calls it "contacto"). Now letter T + "contacto"; never call it dedo anywhere (also fixed the chip on
"Lo que sigue"). Parts are 226 px circles with drawn pictures (scratchpad parts/make_parts.py), DDSP row H and N aligned
over cuerdas and ruido, the new row appears on click.
The S/"sala" circle was also wrong (it is the thesis's "piso de ruido": fixed per-recording hiss, not reverb; the
synth has no room, only the vocoder gives it): now P · "piso de ruido" with a note fading into steady hiss. Use the
thesis names for every part on slides; "sala" only for real room/reverb.
2026-12-04 restructure (user): removed ruido-ataque and timbre (user covers them orally). New slide 6 "comparar":
video DDSP vs Sintetizador on excerpt 277 (listening-test clips ddsp + final = 20-rec synth, same data as DDSP;
14/14 listeners rated it more real, 26 vs 64). New slide 7 "idea-vocoder": NSF (Wang 2019, voice, >=100x faster
than WaveNet) first page | diagram | BigVGAN first page. Then the user offered 3 candidates and chose my pick: Guo et
al. 2022 (ICASSP, singing; DDSP-style harmonic signal into MelGAN/PWG) replaced NSF on that slide; NSF moved to its
notes (compute), SawSing (Wu 2022, ISMIR) went into slide 3's notes; Guo cited in the thesis (guo2022harmonic). The
user reorders slides in the page: re-read deck.json before referring to slide numbers (vocoder slide is 8 now).
Naming on slides 13 (KAD) and 14 (listening), user-approved: never "Final" (ambiguous to the audience). Rows are
"Sintetizador" / "Sintetizador + vocoder" with a grey second line "20 grabaciones" / "100 grabaciones"; the winner
(bold, gold) is "Sintetizador + vocoder · 100 grabaciones". Slide 15 video still says "Sistema final" (not re-rendered).

Defense given 2026-12-04; the user was very happy with how it went. The scripts that drew its pictures and videos
lived in the session scratchpad and were lost in that day's reboot; the deck itself (with its assets) is in the artifact.

**Why:** 10-minute talk; teacher wanted it short. Style rules in [[slides-style]].
**How to apply:** edit that same artifact (never create another); deck files staged in the session scratchpad
are disposable — read the live files with read_file before changing.
