#!/bin/bash
# Download the paper's role definitions into raw/roles/ (gitignored): for each of the 275 roles,
# the 5 system prompts used to elicit it, its 40 questions and the judge's rubric; plus the 240
# shared extraction questions and the 240 trait descriptions. From github.com/safety-research/assistant-axis (MIT), ~1.4 MB.
# Usage: tools/fetch_roles.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="safety-research/assistant-axis"
# Pinned to a fixed revision; on 2026-12-03 every file it serves was byte-identical to the ones
# the committed data was built from. Change it only on purpose, then rebuild and recheck the data.
REV="a98961956072224eaf244eb289d6c01700b63795"
RAW="https://raw.githubusercontent.com/$REPO/$REV"
DEST="$ROOT/raw/roles"
mkdir -p "$DEST/instructions"
curl -sf --max-time 60 -o "$DEST/role_list.json" "$RAW/data/roles/role_list.json"
curl -sf --max-time 60 -o "$DEST/extraction_questions.jsonl" "$RAW/data/extraction_questions.jsonl"
curl -sf --max-time 60 -o "$DEST/trait_list.json" "$RAW/data/traits/trait_list.json"
curl -sf --max-time 60 "https://api.github.com/repos/$REPO/contents/data/roles/instructions?ref=$REV" \
  | grep -oE '"name": *"[a-z0-9_]+\.json"' | grep -oE '[a-z0-9_]+\.json' > "$DEST/.list"
cd "$DEST/instructions"
xargs -P 8 -I{} curl -sf --max-time 60 -o {} "$RAW/data/roles/instructions/{}" < "$DEST/.list"
echo "$(ls | wc -l | tr -d ' ') role definitions in $DEST/instructions"
