# Síntesis de guitarra

Code of the undergraduate thesis "Síntesis de guitarra" (Proyecto de grado, Ingeniería de Sistemas y Computación,
Universidad de los Andes, 2026).

A classical guitar synthesizer: a structured DDSP model whose parts follow the instrument (strings with inharmonicity,
body, pluck attack, contact, noise floor, residual noise), trained on GAPS (nylon-string classical guitar recordings
with aligned scores), followed by a neural vocoder (BigVGAN-v2, fine-tuned) that turns its output into realistic audio.
24 kHz, mono. It is a resynthesis model: besides the notes (MIDI) it reads controls measured from the recording (each
note's attack spectrum, loudness and pitch curves).

Weights: [huggingface.co/andyy2024/sintesis-guitarra](https://huggingface.co/andyy2024/sintesis-guitarra) (MIT).

## The final system

| Piece | Where |
|---|---|
| DDSP, 100 recordings (12000 steps + 3000 adversarial) | `analysis/results/e6/structured_v12_final_learnedB_data100_noise_strongD_rise/` |
| Vocoder V2 (DDSP waveform injected, DDSP recording embedding; from `p2_real`, 30000 steps) | `analysis/results/e12/v2_recddsp100/` |

## What is here

- `src/tesis/`: the model (`model/guitar_net.py`), synthesis parts (`synth/`), GAPS loading, onsets, voices,
  tablature (`data/`).
- `scripts/`: data preparation (`prepare_gaps.py`), the experiment trainers (`e1`-`e6`, `e12_*`), `weights.py`
  (downloads the weights into place), `setup_external.sh` (BigVGAN code and checkpoint, the KAD environment).
- `analysis/E1_findings.md` ... `E12_findings.md`: one lab notebook per experiment, with every table and listening
  note in the order they were obtained.
- `analysis/`: measurements, reports, figures (`fig_thesis.py`), KAD (`e12_kad*.py`), the listening-test analysis.
- `analysis/results/<experiment>/<run>/`: each model's `config.json`, evaluation history and log (weights on the Hub).
- `analysis/results/slides/listen/audio/<recording>/<model>.mp4`: the same held-out excerpts of five recordings
  rendered by every model compared by ear (`original` = the real recording), with each model's parts under `stems/`.
- `analysis/results/listening_test.json`: results of the blind listening test (14 listeners).

## Setup

Linux, an NVIDIA GPU (developed on an RTX 4090, 24 GB; torch 2.6, CUDA 12.4), git and
[uv](https://docs.astral.sh/uv/). Disk: GAPS 16 GB, processed audio 3 GB, weights 6 GB.

```bash
git clone https://github.com/andyy2024-tesis/sintesis-guitarra.git
cd sintesis-guitarra
uv sync
uv run hf download xavriley/GAPS --repo-type dataset --local-dir data/GAPS    # 16 GB
uv run python scripts/prepare_gaps.py --sr 24000                              # audio and notes -> data/processed/sr24000
uv run python analysis/tab_strings.py                                         # string of each note (20 recordings)
uv run python analysis/tab_strings.py $(cat analysis/results/e12_more_ids.txt) # and the other 80
uv run python scripts/weights.py fetch                                        # weights (6 GB), checksummed
scripts/setup_external.sh                                                     # BigVGAN code + checkpoint, KAD env
```

The per-voice loudness and pitch tracks and the room floor are computed and cached under `data/processed/` the first
time a model uses a recording.

## Common tasks

Render the final system on the five listening excerpts (writes `analysis/results/slides/audio/<recording>/`):

```bash
uv run python analysis/render_slide_audio.py e6/structured_v12_final_learnedB_data100_noise_strongD_rise
uv run python analysis/e12_refine_excerpts.py v2_recddsp100 e6-structured_v12_final_learnedB_data100_noise_strongD_rise
```

Train a DDSP: `scripts/e4_train.py` (model configuration as JSON in `--config`; every run's `config.json` has it),
then the adversarial fine-tune `scripts/e6_adversarial.py`. Train a vocoder on a DDSP: render its training pairs, then
fine-tune from `p2_real` (the final one, as in its `config.json`):

```bash
uv run python scripts/e12_render_ddsp.py e6/structured_v12_final_learnedB_data100_noise_strongD_rise
uv run python scripts/e12_vocoder.py --tag v2_recddsp100 --init p2_real \
  --renders structured_v12_final_learnedB_data100_noise_strongD_rise --input mix --inject mix --rec-emb ddsp \
  --steps 30000 --batch 8 --seg 32768 --eval-every 10000
```

KAD (the realism metric of experiment 12) runs in its own environment:
`external/kadtk/.venv/bin/python analysis/e12_kad.py ...` on clips from `analysis/e12_kad_clips.py`.

## Citation

```bibtex
@misc{botero2026sintesis,
  author       = {Botero Ruiz, Andr{\'e}s},
  title        = {S{\'i}ntesis de guitarra},
  howpublished = {Proyecto de grado, Ingenier{\'i}a de Sistemas y Computaci{\'o}n, Universidad de los Andes},
  year         = {2026},
  url          = {https://github.com/andyy2024-tesis/sintesis-guitarra}
}
```

## License

MIT (`LICENSE`). GAPS (Riley et al., 2024) and BigVGAN (NVIDIA) are MIT too.
