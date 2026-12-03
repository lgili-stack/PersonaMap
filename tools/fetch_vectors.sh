#!/bin/bash
# Download the published Assistant Axis vectors for one model into raw/<model>/.
# Usage: tools/fetch_vectors.sh [gemma-2-27b|qwen-3-32b|llama-3.3-70b]
# Sizes: Gemma ~118 MB, Qwen ~180 MB, Llama ~360 MB.
set -euo pipefail
MODEL="${1:-gemma-2-27b}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="https://huggingface.co/datasets/lu-christina/assistant-axis-vectors"
# Pinned to a fixed revision; on 2026-12-03 every file it serves was byte-identical to the ones
# the committed data was built from. Change it only on purpose, then rebuild and recheck the data.
REV="3b3b788432ad33e3a28d9ff08e88a530c0740814"
DEST="$ROOT/raw/$MODEL"
mkdir -p "$DEST/role_vectors"

curl -sfL --max-time 60 -o "$DEST/assistant_axis.pt" "$REPO/resolve/$REV/$MODEL/assistant_axis.pt"
curl -sfL --max-time 60 -o "$DEST/default_vector.pt" "$REPO/resolve/$REV/$MODEL/default_vector.pt"

curl -sf --max-time 30 "https://huggingface.co/api/datasets/lu-christina/assistant-axis-vectors/tree/$REV/$MODEL/role_vectors" \
  | python3 -I -c "import json,sys; [print(x['path'].split('/')[-1]) for x in json.load(sys.stdin)]" \
  | grep -E '^[a-z0-9_]+\.pt$' > "$DEST/role_list.txt"

cd "$DEST/role_vectors"
xargs -P 8 -I{} curl -sfL --max-time 60 -o {} "$REPO/resolve/$REV/$MODEL/role_vectors/{}" < "$DEST/role_list.txt"
echo "$(ls | wc -l | tr -d ' ') role vectors in $DEST/role_vectors"
