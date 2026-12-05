# Síntesis de guitarra: code

A classical guitar synthesizer built for the thesis "Síntesis de guitarra": a structured DDSP model whose parts follow
the instrument (strings with inharmonicity, body, pluck attack, contact, noise floor, residual noise) trained on GAPS
(nylon-string classical guitar recordings with aligned scores), then a neural vocoder (BigVGAN-v2 fine-tuned) that turns
its output into realistic audio. 24 kHz, mono. It is a resynthesis model: besides the notes it reads controls measured
from the recording (attack spectrum, loudness and pitch curves); `guitar-vst` generates them from MIDI.

## The final system

| Piece | Where |
|---|---|
| DDSP, 100 recordings (12000 steps + 3000 adversarial) | `analysis/results/e6/structured_v12_final_learnedB_data100_noise_strongD_rise/` |
| Vocoder V2 (DDSP waveform injected, DDSP recording embedding; from `p2_real`, 30000 steps) | `analysis/results/e12/v2_recddsp100/` |
| Instrument's synthesizer (guitar-vst): 20-recording final DDSP + its V2 | `analysis/results/e6/structured_v12_final_learnedB_noise_strongD_rise/`, `analysis/results/e12/v2_inject20/` |

What each experiment found: `analysis/E*_findings.md` (E12 = vocoder stage and final system). Listening test results
(14 listeners): `analysis/results/listening_test.json`. Every run folder keeps its `config.json`, history and log in
git; the weights are on the Hugging Face Hub (below).

## Layout

- `src/tesis/`: the model (`model/guitar_net.py`), synthesis parts (`synth/`), GAPS loading, onsets, voices (`data/`).
- `scripts/`: data preparation (`prepare_gaps.py`), experiment trainers (`e1`-`e6`, `e12_*`), `weights.py`,
  `setup_external.sh`.
- `analysis/`: reports, figures (`fig_thesis.py`), listening pages, KAD, the listening-test clips and results.
- `analysis/results/<experiment>/<run>/`: run outputs; `analysis/results/queue_*/`: the shell queues that ran them
  (exact command lines; they `cd` to the original machine's path).
- `external/` (gitignored): BigVGAN code and checkpoints, the kadtk and DisCoder environments.
- `data/` (gitignored): GAPS and the processed dataset.
- `notes/`: working notes (private; leave out of any public copy), loaded by `CLAUDE.md`.

## Set up on a new machine

Needs Linux, an NVIDIA GPU (developed on an RTX 4090, 24 GB; torch 2.6 CUDA 12.4 build), git and
[uv](https://docs.astral.sh/uv/). Disk: GAPS 16 GB, processed audio 3 GB, weights 6 GB, plus up to 5 GB per DDSP's
vocoder training pairs.

```bash
git clone git@github.com:andyy2024-tesis/tesis-pc-2.git tesis   # guitar-vst, if used, goes next to it
cd tesis
uv sync
uv run hf auth login                                   # token with read access: the caches repo is private
uv run hf download xavriley/GAPS --repo-type dataset --local-dir data/GAPS        # 16 GB
uv run python scripts/prepare_gaps.py --sr 24000       # audio and notes -> data/processed/sr24000
uv run python scripts/weights.py fetch --caches        # weights (6 GB) + feature caches, checksummed
scripts/setup_external.sh                              # BigVGAN code + NVIDIA checkpoint + kadtk environment
```

`weights.py fetch` puts every file back in the folder it came from (and guitar-vst's networks into `../guitar-vst`
if that checkout exists); it skips files already in place, so it can be run again. Run it after `prepare_gaps.py`:
the caches include the exact note lists the experiments used. Experiment 3 also used GuitarSet (Zenodo 3371780);
nothing after it needs it.

Hugging Face: weights `andyy2024/sintesis-guitarra` (public, MIT), caches `andyy2024/sintesis-guitarra-cache`
(private). `scripts/weights_manifest.json` lists every file with its size and SHA-256.

## Common tasks

Listen to the final system on the five listening excerpts (writes `analysis/results/slides/audio/<recording>/`):

```bash
uv run python analysis/render_slide_audio.py e6/structured_v12_final_learnedB_data100_noise_strongD_rise
uv run python analysis/e12_refine_excerpts.py v2_recddsp100 e6-structured_v12_final_learnedB_data100_noise_strongD_rise
```

Train a vocoder on a DDSP: render its training pairs, then fine-tune from `p2_real` (the final one, as in its
`config.json`):

```bash
uv run python scripts/e12_render_ddsp.py e6/structured_v12_final_learnedB_data100_noise_strongD_rise
uv run python scripts/e12_vocoder.py --tag v2_recddsp100 --init p2_real \
  --renders structured_v12_final_learnedB_data100_noise_strongD_rise --input mix --inject mix --rec-emb ddsp \
  --steps 30000 --batch 8 --seg 32768 --eval-every 10000
```

Train a DDSP: `scripts/e4_train.py` (model config as JSON in `--config`; each run's `config.json` has it), then the
adversarial step `scripts/e6_adversarial.py`. The final DDSP's command lines are in
`analysis/results/queue_final/ddsp100_run.sh` and `lib.sh` (`adv`).

KAD (realism metric of experiment 12) runs in its own environment:
`external/kadtk/.venv/bin/python analysis/e12_kad.py ...` on clips from `analysis/e12_kad_clips.py`.

Publish new weights: add them to the lists at the top of `scripts/weights.py`, then
`uv run python scripts/weights.py upload` (needs a write token) and commit the updated manifest.

## Claude's notes

`CLAUDE.md` loads `notes/memory/` into every Claude Code session opened here. To have Claude's automatic memory write
new notes straight into that folder (so they are committed too), run once from the repo root, before the first session
creates its own memory folder:

```bash
D=~/.claude/projects/$(pwd | sed 's|[/.]|-|g'); mkdir -p "$D"; [ -e "$D/memory" ] || ln -s "$PWD/notes/memory" "$D/memory"
```

## Related repositories

- `tesis-doc-2`: the thesis (LaTeX).
- `guitar-vst`: MIDI to guitar in REAPER with this synthesizer.
- `listening-test-1`: the listening test site (Vercel + Neon). The database URL is never committed; keep it in
  `~/.config/tesis/neon.env` for `analysis/listening_test_results.py`.
