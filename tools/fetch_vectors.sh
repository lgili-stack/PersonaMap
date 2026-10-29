#!/bin/bash
# Download the published Assistant Axis vectors for one model into raw/<model>/.
# Usage: tools/fetch_vectors.sh [gemma-2-27b|qwen-3-32b|llama-3.3-70b]
# Sizes: Gemma ~118 MB, Qwen ~180 MB, Llama ~360 MB.
set -euo pipefail
MODEL="${1:-gemma-2-27b}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="https://huggingface.co/datasets/lu-christina/assistant-axis-vectors"
DEST="$ROOT/raw/$MODEL"
mkdir -p "$DEST/role_vectors"

curl -sfL --max-time 60 -o "$DEST/assistant_axis.pt" "$REPO/resolve/main/$MODEL/assistant_axis.pt"
curl -sfL --max-time 60 -o "$DEST/default_vector.pt" "$REPO/resolve/main/$MODEL/default_vector.pt"

curl -sf --max-time 30 "https://huggingface.co/api/datasets/lu-christina/assistant-axis-vectors/tree/main/$MODEL/role_vectors" \
  | python3 -I -c "import json,sys; [print(x['path'].split('/')[-1]) for x in json.load(sys.stdin)]" \
  | grep -E '^[a-z0-9_]+\.pt$' > "$DEST/role_list.txt"

cd "$DEST/role_vectors"
xargs -P 8 -I{} curl -sfL --max-time 60 -o {} "$REPO/resolve/main/$MODEL/role_vectors/{}" < "$DEST/role_list.txt"
echo "$(ls | wc -l | tr -d ' ') role vectors in $DEST/role_vectors"
