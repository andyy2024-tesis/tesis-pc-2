#!/usr/bin/env bash
# Outside code and pretrained models that live in external/ (gitignored). Run from anywhere:
#   scripts/setup_external.sh            # BigVGAN code + NVIDIA's pretrained 24 kHz BigVGAN-v2 + the kadtk environment
#   scripts/setup_external.sh --all      # also the 44.1 kHz BigVGAN-v2 (phase 5) and DisCoder (phase 1 ceiling)
# Needs git and uv. Safe to run again: each step is skipped when its folder exists.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT="$REPO/external"
REQ="$REPO/scripts/external"
ALL=0; [[ "${1:-}" == "--all" ]] && ALL=1
mkdir -p "$EXT/ckpt"

# BigVGAN code (scripts/e12_vocoder.py and guitar-vst import it from external/BigVGAN), pinned to the commit used.
if [[ ! -d "$EXT/BigVGAN" ]]; then
  git clone https://github.com/NVIDIA/BigVGAN.git "$EXT/BigVGAN"
  git -C "$EXT/BigVGAN" checkout -q 7d2b454
fi

# Pretrained BigVGAN-v2 (generator + discriminators/optimizers: phase 2 fine-tunes from them).
hf_get() {  # repo, folder
  [[ -f "$EXT/ckpt/$2/bigvgan_generator.pt" ]] && return
  (cd "$REPO" && uv run hf download "$1" bigvgan_generator.pt bigvgan_discriminator_optimizer.pt config.json \
     --local-dir "$EXT/ckpt/$2")
}
hf_get nvidia/bigvgan_v2_24khz_100band_256x bigvgan_v2_24khz_100band_256x
[[ $ALL == 1 ]] && hf_get nvidia/bigvgan_v2_44khz_128band_512x bigvgan_v2_44khz_128band_512x

# kadtk (Kernel Audio Distance, analysis/e12_kad.py) in its own environment: its pins clash with the project's.
# Same packages as on the original machine (CPU torch), plus one fix: kadtk 1.1.0 imports `turtle` by accident.
if [[ ! -x "$EXT/kadtk/.venv/bin/python" ]]; then
  uv venv -p 3.10 "$EXT/kadtk/.venv"
  uv pip install --python "$EXT/kadtk/.venv/bin/python" --index-strategy unsafe-best-match \
     --extra-index-url https://download.pytorch.org/whl/cpu -r "$REQ/kadtk_requirements.txt"
  # tensorflow and tensorflow-cpu write the same files and a parallel install mixes them (import fails with an
  # undefined symbol): reinstall tensorflow alone so its files win, as on the original machine.
  uv pip install --python "$EXT/kadtk/.venv/bin/python" --reinstall-package tensorflow --no-deps tensorflow==2.21.0
  sed -i '/^from turtle import st$/d' "$EXT"/kadtk/.venv/lib/python3.10/site-packages/kadtk/model_loader.py
fi

# DisCoder (phase 1 ceiling only, analysis/e12_discoder.py), also in its own environment.
if [[ $ALL == 1 && ! -d "$EXT/discoder" ]]; then
  git clone https://github.com/ETH-DISCO/discoder.git "$EXT/discoder"
  git -C "$EXT/discoder" checkout -q 8aee1ee
  uv venv -p 3.11 "$EXT/discoder/.venv"
  uv pip install --python "$EXT/discoder/.venv/bin/python" -r "$REQ/discoder_requirements.txt"
fi
echo "external/ ready"
