---
name: vst-plan
description: "Post-thesis project (from 2026-12-01): MIDI -> controls -> final synth + V2 in Reaper; repo guitar-vst, deadline 2026-12-02 night"
metadata:
  node_type: memory
  type: project
  originSessionId: 6701c18f-b230-4c31-983d-9e49a9f1bfec
  modified: 2026-12-01T19:58:23.403Z
---

The user wants the final model ([[ear-verdicts-e11]], [[vocoder-stage]]) as a Reaper instrument ("ripper" = Reaper,
installed on the university PC at ~/opt/REAPER; REAPER_BIN overrides). They chose all four generators: rules, note library, network, and a MIDI-DDSP-style
two-level network trained through the frozen synth. Synth = final 20-recording + V2 (20 presets). Deadline: the
night of 2026-12-02. No real-time VST: an offline Reaper action.

Repo guitar-vst (remote andyy2024-tesis/guitar-vst), checked out next to tesis; push after every commit (university PC: deploy key
~/.ssh/guitar_vst). Its runs/net* come from the Hub (tesis scripts/weights.py fetch). It depends on the tesis repo
(editable path dependency); tesis guitar_net forward now uses torch.as_tensor for the frame features (commit 9fd2358).

Built 2026-12-01:
- data/ database: 80,805 notes from 100 recordings.
- Knobs: loud=velocity, CC20 attack, CC21 brightness, CC22 decay, CC23 vibrato.
- Automatic tab: 75 % agreement with GAPS strings.
- Rules, library and net (net.py).
- train_synth.py: held-out loss 6.11 -> 6.03, ceiling 5.76.
- Reaper action "Custom: Guitar render (guitar-vst)", installed in reaper-kb.ini.
- Test from reaper with an alternate -cfgfile in the scratchpad; quit via a script.

Blind scores (4 passages, fair ceiling 7.25): library 7.73, net-synth 8.06, net 8.12, rules 8.31. Knobs respond
0.7-1.0. Listening page: https://claude.ai/artifact/AVBfsamdW27G5GupnyuTmN (built by eval/make_page.py, published from a
copy in the scratchpad; republish index.html only, the audio stays). The page has a clock per passage so the user can
report times ("B at 4.3 s").

User verdict round 1 (2026-12-01 evening): blind passages all awful except real + ceiling; net good on arpeggios
except a weird note at 3.0 s; presets good. Diagnosis (eval/swap.py, variants.py): attack partials, loudness curves and
pitch curves each cost; vocoder adds nothing; the 3.0 s note was a 48-cent sampled wobble; library leaked own controls
(13-25 %), fixed with holdout. New net defaults: no tails, wobble 0.3, library timbre. Then guitar_vst.tolerant
fine-tunes the synth on measured/library/network/mixed controls (runs/tolerant/, ~45 min) -> round 2 blind test
(keys real, oracle_tol, library, library_tol, net-synth, net-synth_tol; render_all --weights --suffix _tol,
oracle.py --suffix _tol, score.py --out scores_round2.json --ceiling oracle_tol), then make_page.py + publish only new mp3s
(list in scratchpad vst/page_files.json).
Round 2 published 2026-12-01 ~17:50 (page v4). Tolerant synth: held-out synth-only network 6.16->6.07, but after the
vocoder on the blind passages no gain (library 7.93/7.93, net-synth 8.00/8.00, ceiling 7.25->7.39). User: arpeggios
with the network now beat rules/library; "+ net loudness" slightly worst. Next: user's round-2 verdict decides the
vocoder fine-tune (guitar_vst.vocoder_data -> tesis scripts/e12_vocoder.py --init v2_inject20). Reaper dialog with
'Flat velocity' tested headless OK. Kill the test REAPER with ps -eo pid,args | awk '$2 ~ /REAPER\/reaper$/' (grep on
"reaper -cfgfile" matches your own shell). Verdicts 2026-12-01 evening: fine-tuned synth NOT better (dropped, thesis synth
stays); network = the demo; user approved knob re-check + demo (after the network decision) and lane names (done:
'Guitar knob lanes' action, CC names via SetTrackMIDINoteNameEx 128+cc); no within-note lanes; README final later.
Then asked for a better network: level 2 with attention between notes (net.py ControlsAttn, runs/net_attn) vs the
per-note MLP trained as long (runs/net_mlp_long); then through-synth (train_synth --run net_attn), variants.py
attn/attn_supervised/mlp_long_supervised, arpeggios + blind round 3 for the ear.
Result 2026-12-01 ~19:40: attention val loudness loss 0.532 vs 0.593 (MLP long overfits, 0.602), but through the
synth almost a tie (blind 7.98/7.97 vs 8.00; ceiling+loud 7.57 vs 7.58). Round 3 published (page v5); waiting for the
user's ear. User picked "network + synth attention follow" and said stop research, build the final instrument (2026-12-01 ~19:00).
DONE: defaults net-synth/preset 2/follow, NET_RUN=net_attn, weights/net_attn.pt in git (29 MB), knob check final
(1.00/1.00/1.02/1.05), demo/guitar_demo.RPP built by demo/build_demo.sh (headless REAPER, relative media paths; the
tempo reads 120 until the project finishes loading), page v6 'Final instrument' section, final README. Offline render,
not a real-time plugin (user accepted).

**Why:** the user judges by ear ([[ear-verdicts-e12]]). **How to apply:** next = the user's blind verdict, then
improve the winner. Never pkill -f with a pattern that matches your own shell command.
