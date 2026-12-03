#!/bin/bash
# Download what tools/sae_features.py needs into raw/ (gitignored):
#   1. Gemma Scope's layer-22 residual SAE for Gemma 2 27B, the variant Neuronpedia labels
#      (width 131k, average L0 82; SAELens calls it layer_22/width_131k/canonical). 4.8 GB.
#   2. Neuronpedia's feature labels for that SAE (513 gzipped JSONL batches, 169 MB).
# Usage: tools/fetch_features.sh [sae|labels|all]   (default: all; re-running resumes)
set -euo pipefail
WHAT="${1:-all}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [ "$WHAT" = "sae" ] || [ "$WHAT" = "all" ]; then
  DEST="$ROOT/raw/gemma-scope-27b-pt-res/layer_22/width_131k/average_l0_82"
  mkdir -p "$DEST"
  REV="9b1d87066f4858ba060998d0bd8f135fc24a3ca5"   # pinned; the checksum below is checked either way
  URL="https://huggingface.co/google/gemma-scope-27b-pt-res/resolve/$REV/layer_22/width_131k/average_l0_82/params.npz"
  curl -fL --retry 5 --retry-delay 5 -C - --max-time 7200 -o "$DEST/params.npz" "$URL"
  # The repository's published SHA-256 for this file (Hugging Face LFS oid).
  WANT="c3419acb97091daaf6634d2c555b6e55b719e2b21d6946feb8eac144854dd0c1"
  GOT="$(shasum -a 256 "$DEST/params.npz" | cut -d' ' -f1)"
  [ "$GOT" = "$WANT" ] || { echo "params.npz checksum mismatch: $GOT" >&2; exit 1; }
  echo "SAE ok: $DEST/params.npz"
fi

if [ "$WHAT" = "labels" ] || [ "$WHAT" = "all" ]; then
  SRC="https://neuronpedia-datasets.s3.amazonaws.com/v1/gemma-2-27b/22-gemmascope-res-131k/explanations"
  DEST="$ROOT/raw/neuronpedia/gemma-2-27b/22-gemmascope-res-131k/explanations"
  mkdir -p "$DEST"
  curl -sf --max-time 60 "https://neuronpedia-datasets.s3.amazonaws.com/?list-type=2&prefix=v1/gemma-2-27b/22-gemmascope-res-131k/explanations/" \
    | grep -oE 'explanations/batch-[0-9]+\.jsonl\.gz' | sed 's#explanations/##' | sort -u > "$DEST/.list"
  cd "$DEST"
  # skip batches already present and complete
  while read -r f; do [ -s "$f" ] && gzip -t "$f" 2>/dev/null || echo "$f"; done < .list \
    | xargs -P 8 -I{} curl -sfL --retry 3 --max-time 120 -o {} "$SRC/{}"
  echo "$(ls batch-*.jsonl.gz | wc -l | tr -d ' ') of $(wc -l < .list | tr -d ' ') label batches in $DEST"
  # Neuronpedia's labels have no versions. tools/neuronpedia_labels.sha256 lists the batches the
  # committed results were built from (2026-11-30). A difference is reported, not fatal: labels can
  # be updated in place, and the viewer draws them as plain text.
  BAD="$(shasum -a 256 -c "$ROOT/tools/neuronpedia_labels.sha256" 2>/dev/null | grep -vc ': OK$' || true)"
  [ "$BAD" = "0" ] && echo "labels identical to the ones the results were built from" \
    || echo "note: $BAD label batches differ from the ones the committed results were built from" >&2
fi
