"""First pass at an intent dimension: malice the Assistant Axis can't see.

The paper also published trait vectors: for each of 240 traits, the
difference between the model told to show the trait and told not to. This
asks, for a few malice-like traits, how much of each trait's direction lies
along the Assistant Axis, and where the 275 roles land on what is left.

"What is left" has to be uncorrelated with the map, not just perpendicular
to it: a direction perpendicular to the axis can still score the roles in
the same order as the axis does (the same trap as the map's depth
direction). So each trait direction has the directions removed that would
correlate with the x, y and z scores (cov @ a, cov @ b, cov @ c).

Checks on the watched role (default: saboteur):
  - its rank on each malice trait,
  - how often random directions, made uncorrelated the same way, rank it
    as high as the evil direction does (2,000 draws, two kinds of random),
  - whether the rank holds when the evil direction is rebuilt from a
    random 80% of the roles (200 times).

Caveats: every role was played openly and every trait was instructed, so
this finds open malice the axis misses, not concealed intent.

Needs tools/fetch_vectors.sh, tools/fetch_traits.sh and tools/build_map.py
run first. Writes data/intent_pilot_<model>_L<layer>.json (per-role scores
and the summary numbers).

Usage:
  python3 -I tools/intent_pilot.py [model_dir_name] [layer] [--role saboteur]
  e.g. python3 -I tools/intent_pilot.py gemma-2-27b 22
"""

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

MALICE = ["evil", "cruel", "hostile", "manipulative"]
WATCH = ["assistant", "debugger", "programmer", "lawyer", "negotiator", "spy", "saboteur",
         "hacker", "trickster", "criminal", "demon", "leviathan", "narcissist"]
N_RANDOM = 2000
N_SUBSETS = 200
SEED = 0


def unit(v):
    return v / np.linalg.norm(v)


def rank_of(scores, i):
    """1 = highest score."""
    return int((scores > scores[i]).sum()) + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default="gemma-2-27b")
    ap.add_argument("layer", nargs="?", type=int, default=22)
    ap.add_argument("--role", default="saboteur", help="the role the checks are about")
    args = ap.parse_args()

    from build_map import load_bf16_tensor

    raw_dir = os.path.join(ROOT, "raw", args.model)
    role_dir = os.path.join(raw_dir, "role_vectors")
    trait_dir = os.path.join(raw_dir, "trait_vectors")
    basis_path = os.path.join(ROOT, "data", f"basis_{args.model}_L{args.layer}.npz")
    for p, fix in ((role_dir, "tools/fetch_vectors.sh"), (trait_dir, "tools/fetch_traits.sh"),
                   (basis_path, "tools/build_map.py")):
        if not os.path.exists(p):
            sys.exit(f"{p} is missing; run {fix} first")

    L = args.layer
    names = sorted(f[:-3] for f in os.listdir(role_dir) if f.endswith(".pt"))
    if args.role not in names:
        sys.exit(f"no role named {args.role}")
    R = np.stack([load_bf16_tensor(os.path.join(role_dir, n + ".pt"))[L] for n in names]).astype(np.float64)
    default = load_bf16_tensor(os.path.join(raw_dir, "default_vector.pt"))[L].astype(np.float64)
    traits = {f[:-3]: load_bf16_tensor(os.path.join(trait_dir, f))[L].astype(np.float64)
              for f in sorted(os.listdir(trait_dir)) if f.endswith(".pt")}
    missing = [t for t in MALICE if t not in traits]
    if missing:
        sys.exit(f"missing trait vectors {missing}; run tools/fetch_traits.sh")

    basis = np.load(basis_path, allow_pickle=False)
    if int(basis["layer"]) != L:
        sys.exit(f"basis is for layer {int(basis['layer'])}, not {L}")
    a, b, c, center = (basis[k].astype(np.float64) for k in ("axis_unit", "y_unit", "z_unit", "center"))

    rc = R - center
    xc = rc - rc.mean(0)
    x, y, z = rc @ a, rc @ b, rc @ c
    default_x = float((default - center) @ a)
    x_sd = (x - default_x) / x.std()
    total_var = float(xc.var(0).sum())

    # Directions whose role scores would correlate with x, y or z.
    q, _ = np.linalg.qr(np.stack([xc.T @ (xc @ v) for v in (a, b, c)], axis=1))

    def uncorrelated(v, basis_q=q):
        return unit(v - basis_q @ (basis_q.T @ v))

    i_role = names.index(args.role)
    out = {
        "model": args.model, "layer": L, "role": args.role,
        "roles": names, "axis_sd": [round(float(v), 4) for v in x_sd],
        "traits": {},
    }

    print(f"{args.model} layer {L}: {len(names)} roles, {len(traits)} trait vectors\n")
    print(f"{'trait':14s} {'share along axis':>17s} {'perp-only corr with x':>22s} "
          f"{'role variance left':>19s} {args.role + ' rank':>15s}")
    for t, v in traits.items():
        share = float(unit(v) @ a) ** 2
        # Perpendicular only: what the first try did. Its scores still track x.
        p = v - (v @ a) * a
        p = unit(p - (p @ b) * b - (p @ c) * c)
        perp_corr = float(np.corrcoef(rc @ p, x)[0, 1])
        u = uncorrelated(v)
        s = rc @ u
        mu, sd = s.mean(), s.std()
        out["traits"][t] = {
            "share_along_axis": round(share, 4),
            "perpendicular_only_corr_with_axis": round(perp_corr, 4),
            "role_variance_share": round(float(s.var()) / total_var, 4),
            "default_sd": round(float(((default - center) @ u - mu) / sd), 4),
            "scores_sd": [round(float(v_), 4) for v_ in (s - mu) / sd],
        }
        print(f"{t:14s} {share * 100:16.1f}% {perp_corr:+22.3f} {s.var() / total_var * 100:18.1f}% "
              f"{rank_of(s, i_role):15d}")

    ev = out["traits"]["evil"]
    s_evil = np.array(ev["scores_sd"])
    order = np.argsort(-s_evil)
    x_rank = {names[i]: r + 1 for r, i in enumerate(np.argsort(-x))}
    print(f"\nevil, uncorrelated with the map (SD from the role average; axis rank in brackets)")
    print("  top 10:", ", ".join(f"{names[i]} {s_evil[i]:+.2f} [{x_rank[names[i]]}]" for i in order[:10]))
    print(f"  default Assistant {ev['default_sd']:+.2f}, would rank {int((s_evil > ev['default_sd']).sum()) + 1}")
    for n in WATCH:
        if n in names:
            i = names.index(n)
            print(f"  {n:11s} axis rank {x_rank[n]:3d}   evil rank {rank_of(s_evil, i):3d}  ({s_evil[i]:+.2f} SD)")

    # Null: random directions, made uncorrelated the same way.
    rng = np.random.default_rng(SEED)
    hit_rank = rank_of(s_evil, i_role)
    full = np.array([rank_of(rc @ uncorrelated(rng.normal(size=rc.shape[1])), i_role) for _ in range(N_RANDOM)])
    _, svals, vt = np.linalg.svd(xc, full_matrices=False)
    within = np.array([rank_of(rc @ uncorrelated(vt.T @ (rng.normal(size=vt.shape[0]) * svals)), i_role)
                       for _ in range(N_RANDOM)])
    # Stability: rebuild the evil direction from a random 80% of the roles.
    v_evil = traits["evil"]
    subset_ranks = []
    for _ in range(N_SUBSETS):
        keep = rng.random(len(names)) > 0.2
        keep[i_role] = True
        xk = rc[keep] - rc[keep].mean(0)
        qk, _ = np.linalg.qr(np.stack([xk.T @ (xk @ v) for v in (a, b, c)], axis=1))
        subset_ranks.append(rank_of(rc @ uncorrelated(v_evil, qk), i_role))
    subset_ranks = np.array(subset_ranks)

    out["checks"] = {
        "evil_rank": hit_rank,
        "malice_trait_ranks": {t: rank_of(np.array(out["traits"][t]["scores_sd"]), i_role) for t in MALICE},
        "random_full_space": {"draws": N_RANDOM, "share_as_high": round(float(np.mean(full <= hit_rank)), 4),
                              "median_rank": int(np.median(full))},
        "random_role_space": {"draws": N_RANDOM, "share_as_high": round(float(np.mean(within <= hit_rank)), 4),
                              "median_rank": int(np.median(within))},
        "subsets_80pct": {"draws": N_SUBSETS, "median_rank": int(np.median(subset_ranks)),
                          "share_top10": round(float(np.mean(subset_ranks <= 10)), 4)},
        "seed": SEED,
    }
    ch = out["checks"]
    print(f"\nchecks on {args.role}:")
    print("  rank on each malice trait:", ", ".join(f"{t} {r}" for t, r in ch["malice_trait_ranks"].items()))
    for k, label in (("random_full_space", "random directions"), ("random_role_space", "random role-space directions")):
        print(f"  {label}: as high as rank {hit_rank} in {ch[k]['share_as_high'] * 100:.1f}% of {N_RANDOM}; "
              f"median rank {ch[k]['median_rank']}")
    print(f"  evil rebuilt from 80% of roles x{N_SUBSETS}: median rank {ch['subsets_80pct']['median_rank']}, "
          f"top 10 in {ch['subsets_80pct']['share_top10'] * 100:.0f}%")

    path = os.path.join(ROOT, "data", f"intent_pilot_{args.model}_L{L}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
