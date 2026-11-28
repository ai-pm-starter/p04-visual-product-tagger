#!/usr/bin/env bash
# P4-09: upload the app to a Hugging Face Space (Docker). Needs `hf auth login` done by the PM first.
# Usage: bash scripts/deploy_space.sh <hf-username>/visual-product-tagger
set -euo pipefail
SPACE="${1:?Usage: bash scripts/deploy_space.sh <hf-username>/<space-name>}"
HF=".venv/bin/hf"
$HF repo create "$SPACE" --repo-type space --space-sdk docker --exist-ok >/dev/null
$HF upload "$SPACE" space/README.md README.md --repo-type space --commit-message "Space card"
$HF upload "$SPACE" space/Dockerfile Dockerfile --repo-type space --commit-message "Dockerfile"
$HF upload "$SPACE" requirements.txt requirements.txt --repo-type space --commit-message "Requirements"
$HF upload "$SPACE" app app --repo-type space --exclude "__pycache__/*" --exclude "*.pyc" --commit-message "App"
echo "Uploaded. Build log: https://huggingface.co/spaces/$SPACE?logs=build"
