---
license: mit
tags:
- audio
- guitar
- ddsp
- vocoder
- audio-synthesis
datasets:
- xavriley/GAPS
base_model: nvidia/bigvgan_v2_24khz_100band_256x
---

# Síntesis de guitarra: weights

Weights of a classical guitar synthesizer (undergraduate thesis "Síntesis de guitarra"): a structured DDSP model whose
parts follow the instrument (strings with inharmonicity, body, pluck attack, contact, noise floor, residual noise),
followed by a neural vocoder (BigVGAN-v2 fine-tuned to turn the DDSP output into realistic audio). 24 kHz, mono.
Trained on GAPS, nylon-string classical guitar recordings with aligned scores.

Code, lab notebooks and audio excerpts: [github.com/andyy2024-tesis/sintesis-guitarra](https://github.com/andyy2024-tesis/sintesis-guitarra)
(`uv run python scripts/weights.py fetch` there downloads these files into place).

The model does **resynthesis**: besides the notes (MIDI), it reads controls measured from a recording (each note's
attack spectrum, loudness and pitch curves). To play from MIDI alone, a control network makes those controls
(`guitar-vst/runs/`).

## Files

Paths mirror the code: `tesis/` = the repository above, `guitar-vst/` = a MIDI-to-controls instrument built on it.

| Path | What |
|---|---|
| `tesis/analysis/results/e6/structured_v12_final_learnedB_data100_noise_strongD_rise/` | **Final DDSP** (100 recordings, adversarial fine-tuning) |
| `tesis/analysis/results/e12/v2_recddsp100/generator.pt` | **Final vocoder** (V2: DDSP waveform injected, DDSP recording embedding) on that DDSP |
| `tesis/analysis/results/e12/v2_recddsp100/last.pt` | Same run with discriminators and optimizers, to resume training |
| `tesis/analysis/results/e6/structured_v12_final_learnedB_noise_strongD_rise/` | 20-recording final DDSP (the instrument's synthesizer) |
| `tesis/analysis/results/e12/v2_inject20/generator.pt` | Its V2 vocoder |
| `tesis/analysis/results/e12/p2_real/last.pt` | BigVGAN-v2 24 kHz fine-tuned on real GAPS audio: start of every V2 fine-tune |
| `tesis/analysis/results/e{2,4,6}/…` | Every other DDSP run of the thesis experiments (ablations, earlier versions) |
| `guitar-vst/runs/net*/` | MIDI-to-controls networks (per-note MLP and attention between notes) |

Files are PyTorch `torch.save` outputs; checkpoints that store optimizer state or configs need
`torch.load(..., weights_only=False)`, so load them only from this repository.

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

## Credits and license

- Data: GAPS (Riley et al., 2024), MIT.
- Base vocoder: NVIDIA BigVGAN-v2 (Lee et al., 2023), MIT.
- These weights: MIT.
