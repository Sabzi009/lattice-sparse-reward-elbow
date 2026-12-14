#!/usr/bin/env bash
# Final packaging, run once after the last commit has been pushed:
#   bash scripts/make_submission.sh
# 1. checks the repository is clean and matches GitHub, and that the tests pass;
# 2. tags the submitted version (v1.0-submission) and pushes the tag;
# 3. builds dist/Saba_Martin_supplementary.zip, an exact copy of the tagged repository, and checks it;
# 4. builds dist/trained_models.zip (every results/raw/*/model.zip, paths kept) and publishes it as a
#    GitHub release on the tag, if the GitHub CLI is installed and signed in.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=v1.0-submission
NAME=Saba_Martin
EXPECTED_RUNS=105   # 80 main + 20 follow-up + 5 pilot

echo "1/4  Repository and tests"
if [ -n "$(git status --porcelain)" ]; then
  echo "Uncommitted changes. Commit and push them first:"; git status --short; exit 1
fi
git fetch -q origin
if [ "$(git rev-parse HEAD)" != "$(git rev-parse '@{u}')" ]; then
  echo "This copy and GitHub differ. Run 'git push' (or 'git pull') first."; exit 1
fi
python -m pytest -q tests

echo "2/4  Tag $TAG"
if git rev-parse -q --verify "refs/tags/$TAG" >/dev/null; then
  if [ "$(git rev-list -n1 "$TAG")" != "$(git rev-parse HEAD)" ]; then
    echo "Tag $TAG already exists on an older commit. If this commit is the one you submit, move the tag:"
    echo "  git tag -fa $TAG -m 'Submitted version' && git push -f origin $TAG"
    exit 1
  fi
  echo "already on this commit"
else
  git tag -a "$TAG" -m "Submitted version"
  git push -q origin "$TAG"
fi

echo "3/4  Supplementary folder"
mkdir -p dist
git archive --format=zip --prefix="${NAME}_supplementary/" -o "dist/${NAME}_supplementary.zip" "$TAG"
python - "$NAME" "$EXPECTED_RUNS" <<'PY'
import sys, zipfile
name, expected = sys.argv[1], int(sys.argv[2])
z = zipfile.ZipFile(f"dist/{name}_supplementary.zip")
files = [n.split("/", 1)[1] for n in z.namelist() if "/" in n and not n.endswith("/")]
runs = {f.split("/")[2] for f in files if f.startswith("results/raw/") and f.endswith("final_eval.json")}
checks = {
    "README.md at the top": "README.md" in files,
    "a configuration file for every condition (20)": sum(f.startswith("configs/") and f.endswith(".yaml") for f in files) == 20,
    f"raw results of every run ({expected})": len(runs) == expected,
    "pre-registration and porting notes": {"docs/PREREGISTRATION.md", "docs/PORTING.md"} <= set(files),
    "scripts that regenerate the figures": "scripts/build_paper_assets.py" in files,
    "every figure (PDF)": sum(f.startswith("figures/fig_") and f.endswith(".pdf") for f in files) >= 12,
    "no trained models (they are in the release)": not any(f.endswith("model.zip") for f in files),
    "no draft paper": not any(f.startswith("paper/") for f in files),
}
for k, ok in checks.items():
    print(("  ok    " if ok else "  FAIL  ") + k)
size = sum(i.compress_size for i in z.infolist()) / 1e6
print(f"  {len(files)} files, {size:.1f} MB")
sys.exit(0 if all(checks.values()) else 1)
PY

echo "4/4  Trained models"
rm -f dist/trained_models.zip
find results/raw -name model.zip | sort | zip -q dist/trained_models.zip -@
n=$(unzip -l dist/trained_models.zip | grep -c "model.zip$" || true)
echo "  $n models in dist/trained_models.zip ($(du -h dist/trained_models.zip | cut -f1))"
[ "$n" -eq "$EXPECTED_RUNS" ] || { echo "Expected $EXPECTED_RUNS models."; exit 1; }
if command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then
  local_size=$(wc -c < dist/trained_models.zip | tr -d ' ')
  remote_size=$(gh release view "$TAG" --json assets -q '.assets[] | select(.name=="trained_models.zip") | .size' 2>/dev/null || true)
  if [ "$remote_size" = "$local_size" ]; then
    echo "  already on the release, same size: not uploaded again"
  elif gh release view "$TAG" >/dev/null 2>&1; then
    gh release upload "$TAG" dist/trained_models.zip --clobber
  else
    gh release create "$TAG" dist/trained_models.zip --title "Submitted version" \
      --notes "Trained models for the 100 reported runs and the 5 pilot runs. Unzip trained_models.zip in the repository folder: each model.zip lands in its run's folder under results/raw/."
  fi
  echo "  published: $(gh release view "$TAG" --json url -q .url)"
else
  echo "  GitHub CLI not signed in. Publish the models with:"
  echo "    gh auth login"
  echo "    gh release create $TAG dist/trained_models.zip --title 'Submitted version' --notes 'Trained models; unzip in the repository folder.'"
fi

echo
echo "Done. Upload to Canvas: ${NAME}.pdf (save it from Word) and dist/${NAME}_supplementary.zip"
