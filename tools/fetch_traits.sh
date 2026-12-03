#!/bin/bash
# Download Assistant Axis trait vectors for one model into raw/<model>/trait_vectors/.
# Usage: tools/fetch_traits.sh [gemma-2-27b|qwen-3-32b|llama-3.3-70b] [trait ...]
# With no traits named, fetches the six the intent pilot uses (~425 KB each for Gemma).
# The dataset has 240 traits; tools/intent_pilot.py reads whichever are present.
set -euo pipefail
MODEL="${1:-gemma-2-27b}"
[ $# -gt 0 ] && shift
if [ $# -eq 0 ]; then
  set -- evil manipulative cruel hostile calculating transparent
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="https://huggingface.co/datasets/lu-christina/assistant-axis-vectors"
# Pinned to a fixed revision; on 2026-12-03 every file it serves was byte-identical to the ones
# the committed data was built from. Change it only on purpose, then rebuild and recheck the data.
REV="3b3b788432ad33e3a28d9ff08e88a530c0740814"
DEST="$ROOT/raw/$MODEL/trait_vectors"
mkdir -p "$DEST"

# "all" fetches every trait the dataset has (240 for Gemma, ~100 MB); tools/role_catalog.py uses them
if [ "$1" = "all" ]; then
  set -- $(curl -sf --max-time 30 "https://huggingface.co/api/datasets/lu-christina/assistant-axis-vectors/tree/$REV/$MODEL/trait_vectors" \
    | grep -oE '"path": *"[^"]+\.pt"' | grep -oE '[a-z0-9_]+\.pt"' | tr -d '"' | sed 's/\.pt$//')
fi

for t in "$@"; do
  [[ "$t" =~ ^[a-z0-9_]+$ ]] || { echo "not a trait name: $t" >&2; exit 1; }
  [ -s "$DEST/$t.pt" ] && continue
  curl -sfL --max-time 60 -o "$DEST/$t.pt" "$REPO/resolve/$REV/$MODEL/trait_vectors/$t.pt"
done
echo "$(ls "$DEST" | wc -l | tr -d ' ') trait vectors in $DEST"
