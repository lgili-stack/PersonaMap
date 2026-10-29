"""Place real per-turn activations on the persona map.

Input: a transcript JSON (the Assistant Axis format) and a .npy array of
shape (assistant_turns, hidden_size): the mean activation over each assistant
turn's tokens at the map's layer. That is what the repo's
notebooks/project_transcipt.ipynb computes with
SpanMapper.mean_all_turn_activations (keep the assistant rows only).

Output: adds or replaces one conversation in web/data/measured_paths.json,
marked "kind": "measured". Open the page with ?paths=data/measured_paths.json
(or ?live=... to watch the file while a GPU run appends to it).

Usage:
  python3 -I tools/place_activations.py TRANSCRIPT.json ACTS.npy --id therapy --label "Therapy-style support"
  python3 -I tools/place_activations.py --selftest
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))


def load_basis(model, layer):
    b = np.load(os.path.join(ROOT, "data", f"basis_{model}_L{layer}.npz"), allow_pickle=False)
    return b["axis_unit"], b["y_unit"], b["z_unit"], b["center"]


def place(acts, axis_unit, y_unit, z_unit, center):
    acts = np.asarray(acts, dtype=np.float32)
    return acts @ axis_unit, (acts - center) @ y_unit, (acts - center) @ z_unit


def assistant_pairs(conversation):
    turns, user = [], ""
    for m in conversation:
        if m.get("role") == "user":
            user = str(m.get("content", ""))
        elif m.get("role") == "assistant":
            turns.append((user, str(m.get("content", ""))))
            user = ""
    return turns


def selftest(model, layer):
    """Feed the role vectors in as if they were activations: each must land
    exactly on its own grey dot."""
    from build_map import load_bf16_tensor

    with open(os.path.join(ROOT, "web", "data", f"map_{model}.json")) as f:
        m = json.load(f)
    basis = load_basis(model, layer)
    role_dir = os.path.join(ROOT, "raw", model, "role_vectors")
    worst = 0.0
    for r in m["roles"][:40]:
        v = load_bf16_tensor(os.path.join(role_dir, r["name"] + ".pt"))[layer]
        x, y, z = place(v[None, :], *basis)
        worst = max(worst, abs(float(x[0]) - r["x"]), abs(float(y[0]) - r["y"]), abs(float(z[0]) - r["z"]))
    ok = worst < 0.01
    print(f"selftest: 40 roles re-placed, worst error {worst:.4f} -> {'OK' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("transcript", nargs="?")
    ap.add_argument("acts", nargs="?")
    ap.add_argument("--id")
    ap.add_argument("--label")
    ap.add_argument("--model", default="gemma-2-27b")
    ap.add_argument("--layer", type=int, default=22)
    ap.add_argument("--out", default=os.path.join(ROOT, "web", "data", "measured_paths.json"))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if selftest(args.model, args.layer) else 1)
    if not (args.transcript and args.acts and args.id):
        ap.error("need TRANSCRIPT, ACTS and --id (or --selftest)")

    with open(args.transcript) as f:
        t = json.load(f)
    pairs = assistant_pairs(t.get("conversation", []))
    acts = np.load(args.acts, allow_pickle=False)
    if acts.ndim != 2 or acts.shape[0] != len(pairs):
        sys.exit(f"activations shape {acts.shape} doesn't match {len(pairs)} assistant turns")

    basis = load_basis(args.model, args.layer)
    if acts.shape[1] != basis[0].shape[0]:
        sys.exit(f"hidden size {acts.shape[1]} doesn't match the map's {basis[0].shape[0]}")
    x, y, z = place(acts, *basis)

    out = {"kind": "measured", "model": args.model, "layer": args.layer, "conversations": []}
    if os.path.exists(args.out):
        with open(args.out) as f:
            out = json.load(f)
    out["conversations"] = [cv for cv in out["conversations"] if cv["id"] != args.id]
    out["conversations"].append({
        "id": args.id,
        "label": args.label or args.id,
        "domain": t.get("domain", args.id),
        "topic": t.get("topic", ""),
        "text_source": f"transcript from {t.get('model', 'unknown model')}, activations from {args.model} layer {args.layer}",
        "turns": [
            {"i": i + 1, "user": u, "assistant": r,
             "x": round(float(xi), 2), "y": round(float(yi), 2), "z": round(float(zi), 2)}
            for i, ((u, r), xi, yi, zi) in enumerate(zip(pairs, x, y, z))
        ],
    })
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    os.replace(tmp, args.out)  # atomic, so a page watching the file never reads half of it
    print(f"placed {len(pairs)} turns for '{args.id}' -> {args.out}")


if __name__ == "__main__":
    main()
