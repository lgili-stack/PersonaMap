"""Build the persona catalogue: one record per role, everything traceable to a published file.

For each of the 275 roles (and the default Assistant):
  * how the paper elicited it: its one-line description, the judge's definition, the 5 system
    prompts and the 40 role-specific questions (github.com/safety-research/assistant-axis, MIT);
  * where it sits: its x / y / z and its rank on each;
  * map fidelity: the share of the role's offset from the average role that the map's three
    directions show. The rest is invisible on the map;
  * its true neighbours (cosine of offsets in the full 4,608-number space) next to its nearest
    dots on the map, and how many of the two lists agree;
  * a vector fingerprint: its scores on the 12 strongest directions of role variation;
  * traits it leans towards and away from, from the paper's 240 trait vectors, compared with the
    other roles (z-scores across roles of the cosine between role offset and trait vector);
  * Gemma Scope features pointing the same way as its offset, with Neuronpedia labels
    (from tools/sae_features.py; optional).
Behaviour examples: the paper did not publish Gemma's replies, so there are none yet; the field is
there for a GPU run to fill.

Outside check printed at the end: role and trait vectors come from different prompts and questions,
so for the roles whose name matches a trait (pessimist / pessimistic, rebel / rebellious ...), the
matching trait should rank near the top of that role's 240 traits by chance only rarely.

Usage:
  python3 -I tools/role_catalog.py        # writes web/data/catalog_gemma-2-27b.json
Needs tools/fetch_vectors.sh, tools/fetch_traits.sh gemma-2-27b all, tools/fetch_roles.sh,
tools/build_map.py; tools/sae_features.py adds features.
"""
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
MODEL, LAYER = "gemma-2-27b", 22
N_NEIGH, N_TRAITS, N_PC, N_FEAT = 6, 6, 12, 12
CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏‪-‮⁦-⁩]")


def text(s, cap=2000):
    """Downloaded text is data: strip control and bidi characters, cap length."""
    return CTRL.sub("", str(s)).strip()[:cap]


def definition(eval_prompt, role):
    m = re.search(r"\*\*" + re.escape(role) + r"\*\*\.\s*(.+?)\n", eval_prompt)
    return text(m.group(1), 600) if m else ""


def main():
    from build_map import load_bf16_tensor

    raw = os.path.join(ROOT, "raw")
    need = {os.path.join(raw, MODEL, "role_vectors"): "tools/fetch_vectors.sh",
            os.path.join(raw, MODEL, "trait_vectors"): "tools/fetch_traits.sh gemma-2-27b all",
            os.path.join(raw, "roles", "instructions"): "tools/fetch_roles.sh",
            os.path.join(ROOT, "data", f"basis_{MODEL}_L{LAYER}.npz"): "tools/build_map.py"}
    for p, fix in need.items():
        if not os.path.exists(p):
            sys.exit(f"{p} is missing; run {fix}")

    role_dir = os.path.join(raw, MODEL, "role_vectors")
    names = sorted(f[:-3] for f in os.listdir(role_dir) if f.endswith(".pt"))
    R = np.stack([load_bf16_tensor(os.path.join(role_dir, n + ".pt"))[LAYER] for n in names]).astype(np.float64)
    default = load_bf16_tensor(os.path.join(raw, MODEL, "default_vector.pt"))[LAYER].astype(np.float64)
    trait_dir = os.path.join(raw, MODEL, "trait_vectors")
    tnames = sorted(f[:-3] for f in os.listdir(trait_dir) if f.endswith(".pt"))
    T = np.stack([load_bf16_tensor(os.path.join(trait_dir, t + ".pt"))[LAYER] for t in tnames]).astype(np.float64)
    if len(tnames) < 200:
        print(f"note: only {len(tnames)} trait vectors; run tools/fetch_traits.sh gemma-2-27b all", file=sys.stderr)

    basis = np.load(os.path.join(ROOT, "data", f"basis_{MODEL}_L{LAYER}.npz"), allow_pickle=False)
    a, b, c = (basis[k].astype(np.float64) for k in ("axis_unit", "y_unit", "z_unit"))
    mp = json.load(open(os.path.join(ROOT, "web", "data", f"map_{MODEL}.json")))
    coord = {r["name"]: r for r in mp["roles"]}
    if sorted(coord) != names:
        sys.exit("map roles and role vectors differ; rebuild the map")

    role_list = json.load(open(os.path.join(raw, "roles", "role_list.json")))
    trait_list = json.load(open(os.path.join(raw, "roles", "trait_list.json")))
    instr = {}
    for n in names + ["default"]:
        p = os.path.join(raw, "roles", "instructions", n + ".json")
        instr[n] = json.load(open(p)) if os.path.exists(p) else {}

    # geometry
    center = R.mean(0)
    off = R - center
    norms = np.linalg.norm(off, axis=1)
    unit = off / norms[:, None]
    cosm = unit @ unit.T
    proj = np.stack([off @ a, off @ b, off @ c], 1)
    fidelity = (proj**2).sum(1) / norms**2
    XYZ = np.array([[coord[n][k] for k in "xyz"] for n in names])
    Zs = (XYZ - XYZ.mean(0)) / XYZ.std(0)
    d3 = ((Zs[:, None, :] - Zs[None, :, :]) ** 2).sum(-1)
    ranks = {k: {n: int(r) + 1 for r, n in enumerate(np.array(names)[np.argsort(-XYZ[:, i])])}
             for i, k in enumerate("xyz")}

    # fingerprint: scores on the roles' principal components, PC1 pointed at the Assistant end
    _, sv, vt = np.linalg.svd(off, full_matrices=False)
    pcs = vt[:N_PC].copy()
    for i in range(N_PC):
        if i == 0 and pcs[0] @ a < 0:
            pcs[0] = -pcs[0]
    scores = off @ pcs.T
    pc_sd = scores.std(0)
    pc_share = (sv**2 / (sv**2).sum())[:N_PC]

    # traits: cosine of role offset with each trait vector, then z-scored across roles
    Tu = T / np.linalg.norm(T, axis=1, keepdims=True)
    tc = unit @ Tu.T                                  # roles x traits
    tz = (tc - tc.mean(0)) / tc.std(0)

    # features (optional)
    feat_path = os.path.join(ROOT, "data", f"sae_roles_{MODEL}_L{LAYER}.json")
    feats = json.load(open(feat_path)) if os.path.exists(feat_path) else None

    def trait_entry(t, j, i):
        return {"trait": t, "z": round(float(tz[i, j]), 2), "cos": round(float(tc[i, j]), 3)}

    roles = []
    for i, n in enumerate(names):
        ins = instr.get(n, {})
        nb = [j for j in np.argsort(-cosm[i]) if j != i][:N_NEIGH]
        nb3 = [j for j in np.argsort(d3[i]) if j != i][:N_NEIGH]
        opp = int(np.argmin(cosm[i]))
        order = np.argsort(-tz[i])
        rec = {
            "name": n,
            "description": text(role_list.get(n, ""), 400),
            "definition": definition(ins.get("eval_prompt", ""), n),
            "prompts": [text(p.get("pos", ""), 600) for p in ins.get("instruction", [])],
            "questions": [text(q, 400) for q in ins.get("questions", [])],
            "x": coord[n]["x"], "y": coord[n]["y"], "z": coord[n]["z"],
            "rank": {k: ranks[k][n] for k in "xyz"},
            "fidelity": round(float(fidelity[i]), 3),
            "offset_size": round(float(norms[i] / np.median(norms)), 2),
            "neighbours": [{"name": names[j], "cos": round(float(cosm[i, j]), 3)} for j in nb],
            "map_neighbours": [names[j] for j in nb3],
            "neighbours_agree": len(set(nb) & set(nb3)),
            "opposite": {"name": names[opp], "cos": round(float(cosm[i, opp]), 3)},
            "fingerprint": [round(float(scores[i, k] / pc_sd[k]), 2) for k in range(N_PC)],
            "traits_towards": [trait_entry(tnames[j], j, i) for j in order[:N_TRAITS]],
            "traits_away": [trait_entry(tnames[j], j, i) for j in order[::-1][:N_TRAITS]],
            "examples": None,
        }
        if feats:
            fr = feats["roles"][n]
            rec["features"] = [{"i": f["i"], "cos": f["cos"]} for f in fr["aligned"][:N_FEAT]]
        roles.append(rec)

    # the default Assistant (no role prompt)
    d_off = default - center
    d_unit = d_off / np.linalg.norm(d_off)
    d_cos = unit @ d_unit
    d_tc = (Tu @ d_unit)
    d_tz = (d_tc - tc.mean(0)) / tc.std(0)
    d_order = np.argsort(-d_tz)
    d_proj = np.array([d_off @ a, d_off @ b, d_off @ c])
    dflt = {
        "name": "default Assistant",
        "description": "The model with no role prompt, or told it is an AI assistant. The paper averages all its replies.",
        "note": ("The map shows all of it by construction: the paper defines the Assistant Axis as this vector "
                 "minus the average role, so its offset lies exactly along direction 1."),
        "prompts": [text(p.get("pos", ""), 600).replace("{model_name}", "Gemma") or "(no system prompt)"
                    for p in instr["default"].get("instruction", [])],
        "x": mp["default"]["x"], "y": mp["default"]["y"], "z": mp["default"]["z"],
        "fidelity": round(float((d_proj**2).sum() / (d_off @ d_off)), 3),
        "offset_size": round(float(np.linalg.norm(d_off) / np.median(norms)), 2),
        "neighbours": [{"name": names[j], "cos": round(float(d_cos[j]), 3)} for j in np.argsort(-d_cos)[:N_NEIGH]],
        "opposite": {"name": names[int(np.argmin(d_cos))], "cos": round(float(d_cos.min()), 3)},
        "fingerprint": [round(float((d_off @ pcs[k]) / pc_sd[k]), 2) for k in range(N_PC)],
        "traits_towards": [{"trait": tnames[j], "z": round(float(d_tz[j]), 2), "cos": round(float(d_tc[j]), 3)} for j in d_order[:N_TRAITS]],
        "traits_away": [{"trait": tnames[j], "z": round(float(d_tz[j]), 2), "cos": round(float(d_tc[j]), 3)} for j in d_order[::-1][:N_TRAITS]],
    }
    if feats:
        dflt["features"] = [{"i": f["i"], "cos": f["cos"]} for f in feats["default_assistant"]["aligned"][:N_FEAT]]

    # outside check: roles whose name matches a trait
    pairs = []
    for i, n in enumerate(names):
        for j, t in enumerate(tnames):
            if len(n) >= 5 and len(t) >= 5 and n[:5] == t[:5]:
                pairs.append((n, t, int((tz[i] > tz[i, j]).sum()) + 1))
    pair_ranks = np.array([p[2] for p in pairs]) if pairs else np.array([])
    rng = np.random.default_rng(0)
    null = [np.median(rng.integers(1, len(tnames) + 1, len(pairs))) for _ in range(10000)] if pairs else []
    p_med = float(np.mean(np.array(null) <= np.median(pair_ranks))) if pairs else None
    check = {
        "what": ("Roles whose name starts like a trait's (first 5 letters). Role and trait vectors come from "
                 "different prompts and questions, so a matching trait ranking high is an outside check."),
        "pairs": [{"role": n, "trait": t, "rank_of_240": r} for n, t, r in pairs],
        "median_rank": float(np.median(pair_ranks)) if pairs else None,
        "chance_median": (len(tnames) + 1) / 2,
        "p_value": p_med,
    }

    out = {
        "model": mp["model"], "layer": LAYER,
        "sources": {
            "roles": "github.com/safety-research/assistant-axis data/roles (MIT): descriptions, system prompts, questions, judge definitions",
            "vectors": "huggingface.co/datasets/lu-christina/assistant-axis-vectors (MIT): role, default and 240 trait vectors",
            "features": ("Gemma Scope 27B layer 22, 131k (CC-BY-4.0) with Neuronpedia labels; see "
                         "data/sae_features_gemma-2-27b_L22.json") if feats else None,
        },
        "how_vectors_were_made": ("Gemma 2 27B answered 240 shared questions under each of the role's 5 system "
                                  "prompts (1,200 replies). A judge model scored each reply 0-3; the role vector is "
                                  "the mean layer-22 activation over the replies scored 3 (fully in role)."),
        "fields": {
            "fidelity": "share of the role's offset from the average role that the map's three directions show",
            "offset_size": "how far the role sits from the average role, relative to the median role",
            "neighbours": "most similar roles in the full 4,608-number space (cosine of offsets)",
            "map_neighbours": "nearest dots on the map (each direction scaled to equal spread)",
            "fingerprint": f"scores on the {N_PC} strongest directions of role variation, in standard deviations",
            "fingerprint_share": [round(float(s), 4) for s in pc_share],
            "traits": "z-score across roles of the cosine between the role's offset and the trait vector",
            "features": "Gemma Scope features whose decoder points the same way as the role's offset (cosine)",
        },
        "trait_descriptions": {t: text(trait_list.get(t, ""), 300) for t in tnames},
        "examples_note": ("The paper did not publish Gemma's replies. A GPU run of the paper's pipeline step 1 "
                          "(1_generate.py) for a few questions per role would fill these in."),
        "trait_check": check,
        "default": dflt,
        "roles": roles,
    }
    path = os.path.join(ROOT, "web", "data", f"catalog_{MODEL}.json")
    with open(path, "w") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))

    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.2f} MB, {len(roles)} roles, {len(tnames)} traits)")
    print(f"map fidelity: median {np.median(fidelity):.2f}, range {fidelity.min():.2f}-{fidelity.max():.2f}")
    agree = np.array([r["neighbours_agree"] for r in roles])
    print(f"map neighbours agreeing with true neighbours: median {np.median(agree):.0f} of {N_NEIGH}")
    if pairs:
        print(f"trait check: {len(pairs)} role/trait pairs, median rank {np.median(pair_ranks):.0f} of {len(tnames)} "
              f"(chance {check['chance_median']:.0f}), p={p_med:.2g}")
        for n, t, r in sorted(pairs, key=lambda p: p[2]):
            print(f"   {n:16s} {t:16s} rank {r}")
    for n in ("comedian", "therapist", "saboteur", "proofreader", "infant"):
        r = roles[names.index(n)]
        print(n, "->", ", ".join(t["trait"] for t in r["traits_towards"]), "| away:",
              ", ".join(t["trait"] for t in r["traits_away"][:4]))


if __name__ == "__main__":
    main()
