---
name: listening-test
description: "Listening test for other listeners (teacher's request, 2026-11-25) - design, repo listening-test-1 on Vercel, Neon tables, where the DB URL lives"
metadata:
  node_type: memory
  type: project
  originSessionId: 6701c18f-b230-4c31-983d-9e49a9f1bfec
  modified: 2026-11-26T02:17:34.384Z
---

The teacher asked for a test with other listeners instead of only the user's ear. Agreed design (2026-11-25):
4 excerpts (023, 176, 277, 306), 5 s each (same segment in every version, -20 LUFS, WAV), 6 versions shuffled under
letters A-F per listener: real (hidden), ddsp (D2), final (Final + adv), final_v2 (-> V2), x5 (100 rec 5x + adv),
v2_100 (V2 + DDSP vector on first-100 pairs). Per version (changed 2026-11-26 at the user's request: 4 sliders was
too much, "sala" confounded by recording setup, "how many noises" on a slider made no sense): realismo slider 0-100 +
yes/no ruido_fondo ("soplido o siseo, como viento") + yes/no ruidos_extranos (clics, zumbidos, chasquidos); neither
preselected; real version gives the baseline yes-rate. Plus per excerpt "which did you like most". Anonymous listener questions (instrumento, años, escucha) + consent.
Participants: the user's friends, no Claude account (so not an artifact db: outside viewers can't write).

Site: repo andyy2024-tesis/listening-test-1 (Vite React + Tailwind, deployed on Vercel; DATABASE_URL is a Vercel env var).
Endpoint api/submit.py (Python, psycopg) inserts only. Neon tables participantes, respuestas (one row per version
rating) and view resumen; the user reads results in the Neon SQL editor. DB URL for local analysis:
~/.config/tesis/neon.env (outside repos, never commit). Clips: analysis/make_listening_test_clips.py in the code repo.
On the university PC it pushed with deploy key ~/.ssh/tesis_doc_1 (core.sshCommand "ssh -F /dev/null -i ..."); elsewhere use that machine's GitHub auth. The DB URL file must be recreated by hand on a new machine (Neon dashboard -> connection string). Live: https://listening-test-1-two.vercel.app/ (verified end to end 2026-11-25).

**Why:** perceptual evidence for the thesis' final-system claim and H4. **How to apply:** results feed cap. 6 and the
\pendiente spots ([[thesis-writing]]); compare listener scores with KAD ([[vocoder-metric-kad]]).
