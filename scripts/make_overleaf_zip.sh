#!/usr/bin/env bash
# Packs paper/ into paper_overleaf.zip for upload to Overleaf (New Project > Upload Project).
# Run from the repository root after: python scripts/build_paper_assets.py
# The zip is git-ignored (*.zip): the paper stays out of the public repository until it is marked.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f paper/main.tex ] || { echo "paper/main.tex not found"; exit 1; }
[ -f paper/numbers.tex ] || echo "WARNING: paper/numbers.tex missing: run scripts/build_paper_assets.py first (numbers will show as ??Name)."
rm -f paper_overleaf.zip
(cd paper && zip -qr ../paper_overleaf.zip . -x '*.aux' '*.log' '*.out' '*.bbl' '*.blg' '*.fls' '*.fdb_latexmk' '*.synctex.gz' 'main.pdf' '.DS_Store')
echo "Wrote paper_overleaf.zip ($(du -h paper_overleaf.zip | cut -f1)). Upload it to Overleaf, or compile locally: cd paper && latexmk -pdf main"
