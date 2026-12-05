#!/usr/bin/env bash
# Build the public thesis repository (github.com/andyy2024-tesis/sintesis-guitarra) from this private one: the
# committed tree (HEAD) minus private and machine-specific files, the university PC's paths scrubbed from logs, plus
# the public README, LICENSE and CITATION.cff from this folder.
#   scripts/export_public/export.sh <public checkout>   # replaces its files (keeps its .git); then review and commit
# Commit or stash first: only committed files are exported.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
OUT="$(cd "${1:?usage: export.sh <public checkout>}" && pwd)"
[[ -d "$OUT/.git" ]] || { echo "$OUT is not a git checkout" >&2; exit 1; }
[[ "$OUT" != "$REPO" ]] || { echo "refusing to export onto the private repo" >&2; exit 1; }

find "$OUT" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
git -C "$REPO" archive HEAD | tar -x -C "$OUT"
cd "$OUT"

# Private or machine-specific: working notes, the run queues (absolute paths of the university PC), the listening
# pages built for claude.ai (the audio excerpts stay), old slide sources and videos, a scratch notebook, this exporter.
rm -rf notes CLAUDE.md uwu.ipynb scripts/export_public analysis/make_listen_pages.py analysis/results/queue_* \
  analysis/results/slides/video analysis/results/slides/deck_src
rm -f analysis/results/slides/listen/*.html analysis/results/slides/listen/files_pagina*.json
sed -i '/^\.claude\/$/d' .gitignore
cp "$HERE/README.md" "$HERE/LICENSE" "$HERE/CITATION.cff" .

# Paths of the university PC in logs and results -> <repo> / ~
grep -rlIZ --exclude-dir=.git -e '/home/sis.virtual.uniandes.edu.co' . | xargs -0 -r sed -i \
  -e 's#/home/sis\.virtual\.uniandes\.edu\.co/a\.boteror/Documentos/tesis#<repo>#g' \
  -e 's#/home/sis\.virtual\.uniandes\.edu\.co/a\.boteror#~#g'

# Nothing private may be left.
if grep -rIl --exclude-dir=.git -i -e 'claude' -e 'sis\.virtual' -e 'a\.boteror' -e 'neon\.tech' -e 'postgres://' .; then
  echo "private leftovers in the files above" >&2; exit 1
fi
echo "exported $(git -C "$REPO" rev-parse --short HEAD) to $OUT: $(find . -path ./.git -prune -o -type f -print | wc -l) files"
