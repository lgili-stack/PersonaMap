"""Which Gemma Scope features make up each persona and each map direction, with Neuronpedia labels.

Runs offline on downloaded files (tools/fetch_features.sh, fetch_vectors.sh, build_map.py):

  * the SAE: Gemma Scope's layer-22 residual SAE for Gemma 2 27B, width 131k, average L0 82. This is
    the variant Neuronpedia labels (SAELens "layer_22/width_131k/canonical"). It reads the residual
    stream after block 22 (blocks.22.hook_resid_post), the same place the paper's role vectors were
    taken (a forward hook on decoder layer 22's output).
  * Neuronpedia's labels for it, written by gemini-2.5-flash-lite from the features' top activations
    on web text (The Pile). They never saw the roles, so they are an outside check on this map.

What it computes:

  1. Each role vector (mean activation while playing the role) is encoded with the SAE's JumpReLU
     encoder. How well the features rebuild the vectors, and the differences between them, is
     reported: if that is poor, the per-role features can't be trusted, and the output says so.
  2. A role's distinctive features: its activations minus the average over all 275 roles.
  3. For each map direction, the features that track it: Spearman correlation between a feature's
     activation across roles and the roles' coordinate (primary), and the cosine between the
     feature's decoder vector and the direction (secondary).
  4. The pre-registered test in data/label_test_predictions.json: do the labels at each end of each
     direction, and of 20 well-known roles, contain the words predicted before this was run?

Caveats, also written into the output: the SAE was trained on the base model (gemma-2-27b), the
role vectors come from the instruction-tuned model; and a mean activation is not a single token's
activation, so its encoding is a summary, not what fires on any one token.

Usage:
  python3 -I tools/sae_features.py            # gemma-2-27b, layer 22
Writes data/sae_features_gemma-2-27b_L22.json (directions, tests, provenance),
       data/sae_roles_gemma-2-27b_L22.json (per-role features, read by tools/role_catalog.py)
       web/data/features_gemma-2-27b_L22.json (what the viewer shows).
"""
import glob
import gzip
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

MODEL, LAYER = "gemma-2-27b", 22
SAE_REL = "raw/gemma-scope-27b-pt-res/layer_22/width_131k/average_l0_82/params.npz"
SAE_SHA256 = "c3419acb97091daaf6634d2c555b6e55b719e2b21d6946feb8eac144854dd0c1"
LABEL_DIR_REL = "raw/neuronpedia/gemma-2-27b/22-gemmascope-res-131k/explanations"
NP_SOURCE = "gemma-2-27b/22-gemmascope-res-131k"
D_MODEL, N_FEAT = 4608, 131072
TOP_END = 40         # features per direction end (pre-registered)
TOP_ROLE = 20        # distinctive features per role (pre-registered)
MIN_ROLES = 10       # a feature must be active in this many roles for the Spearman ranking
KEEP_ROLE = 24       # features kept per role for the catalogue
KEEP_END = 15        # features kept per direction end for the viewer
COMMON_SHARE = 0.15  # a feature in the top 20 of more roles than this share is generic
CHUNK = 8192


# ---------- safe loading ----------

def npz_member(path, name, mmap=True):
    """Memory-map one array of an uncompressed .npz without unpickling anything.

    Reads the zip's local header and the .npy header by hand and accepts only little-endian
    float32 C-order arrays.
    """
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(name)
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{name}: compressed members are not supported")
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        local = f.read(30)
        if local[:4] != b"PK\x03\x04":
            raise ValueError(f"{name}: bad local header")
        n_name, n_extra = struct.unpack("<HH", local[26:30])
        start = info.header_offset + 30 + n_name + n_extra
        f.seek(start)
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif version in ((2, 0), (3, 0)):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            raise ValueError(f"{name}: npy version {version}")
        data_at = f.tell()
    if dtype != np.dtype("<f4") or fortran:
        raise ValueError(f"{name}: expected little-endian float32 C-order, got {dtype} fortran={fortran}")
    size = int(np.prod(shape)) * 4
    if data_at - start + size != info.file_size:
        raise ValueError(f"{name}: size mismatch")
    if mmap:
        return np.memmap(path, dtype="<f4", mode="r", offset=data_at, shape=tuple(shape))
    with open(path, "rb") as f:
        f.seek(data_at)
        return np.frombuffer(f.read(size), dtype="<f4").reshape(shape)


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


CTRL = re.compile(r"[\x00-\x1f\x7f-\x9f​-‏‪-‮⁦-⁩]")


def clean_label(s):
    """Labels are untrusted text: drop control and bidi characters, collapse spaces, cap length."""
    s = CTRL.sub(" ", str(s))
    s = " ".join(s.split())
    return s[:160]


def load_labels(label_dir):
    """index -> label from Neuronpedia's bulk export (first explanation per feature)."""
    cache = os.path.join(label_dir, "labels_compact.json")
    batches = sorted(glob.glob(os.path.join(glob.escape(label_dir), "batch-*.jsonl.gz")))
    if not batches:
        sys.exit(f"no label batches in {label_dir}; run tools/fetch_features.sh labels")
    if os.path.exists(cache) and os.path.getmtime(cache) >= max(os.path.getmtime(b) for b in batches):
        d = json.load(open(cache))
        return {int(k): v for k, v in d["labels"].items()}, d["meta"]
    labels, dupes, models, other_source = {}, 0, {}, 0
    for b in batches:
        with gzip.open(b, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("modelId") != MODEL or r.get("layer") != "22-gemmascope-res-131k":
                    other_source += 1
                    continue
                i = int(r["index"])
                if not 0 <= i < N_FEAT:
                    continue
                if i in labels:
                    dupes += 1
                    continue
                labels[i] = clean_label(r.get("description", ""))
                m = r.get("explanationModelName", "?")
                models[m] = models.get(m, 0) + 1
    meta = {"labelled": len(labels), "duplicates_skipped": dupes, "other_source_rows": other_source,
            "explainer_models": models, "batches": len(batches)}
    json.dump({"meta": meta, "labels": labels}, open(cache, "w"))
    return labels, meta


# ---------- statistics ----------

def binom_tail(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p)."""
    return float(sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def matcher(prefixes):
    return re.compile(r"\b(?:" + "|".join(re.escape(p) for p in prefixes) + ")", re.IGNORECASE)


def ranks(a):
    from scipy.stats import rankdata
    return rankdata(a, axis=0)


# ---------- main ----------

def main():
    t0 = time.time()
    from build_map import load_bf16_tensor

    sae_path = os.path.join(ROOT, SAE_REL)
    if not os.path.exists(sae_path):
        sys.exit(f"{sae_path} is missing; run tools/fetch_features.sh")
    print("checking the SAE file's SHA-256 …", flush=True)
    got = sha256(sae_path)
    if got != SAE_SHA256:
        sys.exit(f"params.npz checksum {got} does not match the repository's {SAE_SHA256}")

    pred_path = os.path.join(ROOT, "data", "label_test_predictions.json")
    pred = json.load(open(pred_path))
    pred_sha = sha256(pred_path)

    # role vectors, default vector, map coordinates
    raw_dir = os.path.join(ROOT, "raw", MODEL)
    role_dir = os.path.join(raw_dir, "role_vectors")
    names = sorted(f[:-3] for f in os.listdir(role_dir) if f.endswith(".pt"))
    R = np.stack([load_bf16_tensor(os.path.join(role_dir, n + ".pt"))[LAYER] for n in names]).astype(np.float32)
    default = load_bf16_tensor(os.path.join(raw_dir, "default_vector.pt"))[LAYER].astype(np.float32)
    mp = json.load(open(os.path.join(ROOT, "web", "data", f"map_{MODEL}.json")))
    coord = {r["name"]: r for r in mp["roles"]}
    if sorted(coord) != names:
        sys.exit("map roles and role vectors differ; rebuild the map")
    C = {k: np.array([coord[n][k] for n in names]) for k in "xyz"}
    basis = np.load(os.path.join(ROOT, "data", f"basis_{MODEL}_L{LAYER}.npz"), allow_pickle=False)
    U = np.stack([basis["axis_unit"], basis["y_unit"], basis["z_unit"]], 1).astype(np.float32)

    # SAE
    W_enc = npz_member(sae_path, "W_enc.npy")
    W_dec = npz_member(sae_path, "W_dec.npy")
    b_enc = np.array(npz_member(sae_path, "b_enc.npy", mmap=False))
    b_dec = np.array(npz_member(sae_path, "b_dec.npy", mmap=False))
    theta = np.array(npz_member(sae_path, "threshold.npy", mmap=False))
    assert W_enc.shape == (D_MODEL, N_FEAT) and W_dec.shape == (N_FEAT, D_MODEL)

    X = np.vstack([R, default[None]])               # 275 roles + the default Assistant
    acts = np.zeros((X.shape[0], N_FEAT), np.float32)
    recon = np.tile(b_dec, (X.shape[0], 1)).astype(np.float64)
    dec_cos = np.zeros((N_FEAT, 3), np.float32)
    # Each role's offset from the average role (and the default Assistant's), as unit vectors: the
    # features whose decoder points the same way are what the role adds to the average.
    ofs = np.vstack([R - R.mean(0), (default - R.mean(0))[None]]).astype(np.float32)
    ofs /= np.linalg.norm(ofs, axis=1, keepdims=True)
    S = np.zeros((N_FEAT, ofs.shape[0]), np.float32)
    print("encoding role vectors …", flush=True)
    for j in range(0, N_FEAT, CHUNK):
        s = slice(j, j + CHUNK)
        pre = X @ np.asarray(W_enc[:, s]) + b_enc[s]
        a = np.where(pre > theta[s], pre, 0.0).astype(np.float32)   # JumpReLU
        acts[:, s] = a
        Wd = np.asarray(W_dec[s])
        recon += a.astype(np.float64) @ Wd.astype(np.float64)
        nrm = np.linalg.norm(Wd, axis=1, keepdims=True)
        dec_cos[s] = (Wd @ U) / nrm
        S[s] = (Wd @ ofs.T) / nrm
    A_roles, a_default = acts[:-1], acts[-1]
    Xr, Xd = recon[:-1], recon[-1]

    # 1. reconstruction quality
    R64 = R.astype(np.float64)
    cen, cen_hat = R64.mean(0), Xr.mean(0)
    off, off_hat = R64 - cen, Xr - cen_hat
    cos = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
    per_role_cos = np.array([cos(R64[i], Xr[i]) for i in range(len(names))])
    per_role_off_cos = np.array([cos(off[i], off_hat[i]) for i in range(len(names))])
    fve_total = 1 - float(((R64 - Xr) ** 2).sum() / ((R64 - R64.mean()) ** 2).sum())
    fve_between = 1 - float(((off - off_hat) ** 2).sum() / (off**2).sum())
    map_fve = {}
    for k, ax in zip("xyz", range(3)):
        u = U[:, ax].astype(np.float64)
        pr, ph = off @ u, off_hat @ u
        map_fve[k] = round(float(np.corrcoef(pr, ph)[0, 1]), 4)
    l0 = (A_roles > 0).sum(1)
    recon_report = {
        "role_vector_cosine_median": round(float(np.median(per_role_cos)), 4),
        "role_vector_cosine_min": round(float(per_role_cos.min()), 4),
        "variance_explained_all": round(fve_total, 4),
        "variance_explained_between_roles": round(fve_between, 4),
        "offset_cosine_median": round(float(np.median(per_role_off_cos)), 4),
        "offset_cosine_min": round(float(per_role_off_cos.min()), 4),
        "map_coordinate_correlation_after_reconstruction": map_fve,
        "active_features_per_role_median": int(np.median(l0)),
        "active_features_per_role_range": [int(l0.min()), int(l0.max())],
        "default_vector_cosine": round(cos(default.astype(np.float64), Xd), 4),
        "meaning": ("variance_explained_between_roles: share of the differences between role vectors "
                    "that the SAE's reconstruction keeps. map_coordinate_correlation: correlation between "
                    "each role's map coordinate and the same coordinate of its reconstruction."),
    }
    print(json.dumps(recon_report, indent=1), flush=True)

    labels, label_meta = load_labels(os.path.join(ROOT, LABEL_DIR_REL))
    lab = lambda i: labels.get(int(i), "")
    base_all = np.array(sorted(labels))

    # 2. distinctive features per role
    mean_act = A_roles.mean(0)
    active_n = (A_roles > 0).sum(0)
    per_role = {}
    for i, n in enumerate(names):
        d = A_roles[i] - mean_act
        top = np.argsort(-d)[:KEEP_ROLE * 2]
        top = [int(f) for f in top if d[f] > 0][:KEEP_ROLE]
        per_role[n] = {
            "reconstruction_cosine": round(float(per_role_cos[i]), 4),
            "offset_cosine": round(float(per_role_off_cos[i]), 4),
            "active_features": int(l0[i]),
            "distinctive": [{"i": f, "act": round(float(A_roles[i, f]), 2), "vs_mean": round(float(d[f]), 2),
                             "roles_active": int(active_n[f]), "label": lab(f)} for f in top],
        }
    d_def = a_default - mean_act
    top_def = [int(f) for f in np.argsort(-d_def)[:KEEP_ROLE] if d_def[f] > 0]
    default_feats = [{"i": f, "act": round(float(a_default[f]), 2), "vs_mean": round(float(d_def[f]), 2),
                      "roles_active": int(active_n[f]), "label": lab(f)} for f in top_def]

    # 2b. Features whose decoder points the same way as the role's offset from the average role.
    # Exploratory: chosen after the pre-registered encoder ranking (2.) turned out to give mostly the
    # same generic features for every role (see label_test). Features in the top 20 of more than
    # COMMON_SHARE of roles are left out of the catalogue lists as generic; they are listed once.
    n_roles = len(names)
    top_al = {}
    for i, n in enumerate(names + ["__default__"]):
        col = S[:, i]
        ids = np.argpartition(-col, 400)[:400]
        ids = ids[np.argsort(-col[ids])]
        top_al[n] = [int(f) for f in ids if int(f) in labels]
    freq = {}
    for n in names:
        for f in top_al[n][:TOP_ROLE]:
            freq[f] = freq.get(f, 0) + 1
    common = {f for f, c in freq.items() if c > COMMON_SHARE * n_roles}
    common_list = [{"i": f, "label": labels[f], "in_top20_of_roles": freq[f]}
                   for f in sorted(common, key=lambda f: -freq[f])]

    def aligned_list(n, col):
        ids = [f for f in top_al[n] if f not in common][:KEEP_ROLE]
        return [{"i": f, "cos": round(float(S[f, col]), 3), "label": labels[f]} for f in ids]

    for i, n in enumerate(names):
        per_role[n]["aligned"] = aligned_list(n, i)
    default_aligned = aligned_list("__default__", n_roles)

    # 3. features that track each direction
    eligible = np.where(active_n >= MIN_ROLES)[0]
    Ra = ranks(A_roles[:, eligible].astype(np.float64))
    Ra -= Ra.mean(0)
    directions = {}
    for ax, k in enumerate("xyz"):
        rc = ranks(C[k]).astype(np.float64)
        rc -= rc.mean()
        rho = (Ra.T @ rc) / (np.linalg.norm(Ra, axis=0) * np.linalg.norm(rc) + 1e-12)
        order = np.argsort(rho)
        prim = {"high": [int(eligible[j]) for j in order[::-1]], "low": [int(eligible[j]) for j in order]}
        rho_of = dict(zip(eligible.tolist(), rho.tolist()))
        dc = dec_cos[:, ax]
        o2 = np.argsort(dc)
        sec = {"high": [int(f) for f in o2[::-1][:400]], "low": [int(f) for f in o2[:400]]}
        directions[k] = {"primary": prim, "secondary": sec, "rho": rho_of, "dec": dc}

    def labelled_top(ids, n):
        return [f for f in ids if f in labels][:n]

    # 4. the pre-registered tests
    base_cache = {}

    def base_rate(kws):
        key = tuple(kws)
        if key not in base_cache:
            m = matcher(kws)
            base_cache[key] = float(np.mean([bool(m.search(labels[f])) for f in base_all]))
        return base_cache[key]

    def end_test(kws, own_ids, other_ids):
        m = matcher(kws)
        base = base_rate(kws)
        own = labelled_top(own_ids, TOP_END)
        oth = labelled_top(other_ids, TOP_END)
        h_own = sum(bool(m.search(labels[f])) for f in own)
        h_oth = sum(bool(m.search(labels[f])) for f in oth)
        p = binom_tail(h_own, len(own), base)
        ok = (h_own / len(own) >= 2 * base) and p < 0.01 and h_own > h_oth
        return {"hits": h_own, "of": len(own), "base_rate": round(base, 4), "expected": round(base * len(own), 2),
                "opposite_end_hits": h_oth, "p_value": float(f"{p:.3g}"), "supported": bool(ok),
                "matching_features": [f for f in own if m.search(labels[f])]}

    axis_results = {}
    for k, spec in pred["axis_test"]["directions"].items():
        res = {"name": spec["name"]}
        for end, other in (("high", "low"), ("low", "high")):
            e = spec[end]
            res[end] = {"label": e["label"],
                        "primary": end_test(e["keywords"], directions[k]["primary"][end], directions[k]["primary"][other]),
                        "secondary": end_test(e["keywords"], directions[k]["secondary"][end], directions[k]["secondary"][other])}
        axis_results[k] = res

    def role_test(top_of):
        detail, probs = {}, []
        for role, kws in pred["role_test"]["roles"].items():
            m = matcher(kws)
            top = top_of(role)[:TOP_ROLE]
            hits = [f for f in top if m.search(labels[f])]
            p_chance = 1 - (1 - base_rate(kws)) ** len(top)
            probs.append(p_chance)
            detail[role] = {"passed": bool(hits), "matching_features": hits, "of": len(top),
                            "chance_of_pass": round(p_chance, 3)}
        n_pass = sum(r["passed"] for r in detail.values())
        dist = np.zeros(len(probs) + 1)
        dist[0] = 1.0
        for q in probs:   # Poisson-binomial: number of passes expected by chance
            dist[1:] = dist[1:] * (1 - q) + dist[:-1] * q
            dist[0] *= 1 - q
        return {"passed": n_pass, "of": len(detail), "expected_by_chance": round(float(sum(probs)), 2),
                "p_value": float(f"{float(dist[n_pass:].sum()):.3g}"), "detail": detail}

    roles_pre = role_test(lambda r: [f["i"] for f in per_role[r]["distinctive"] if f["i"] in labels])
    roles_expl = role_test(lambda r: top_al[r])

    # ---------- write ----------
    def end_list(k, method, end, n=KEEP_END):
        ids = labelled_top(directions[k][method][end], n)
        key = "rho" if method == "primary" else "cos"
        val = (lambda f: directions[k]["rho"][f]) if method == "primary" else (lambda f: float(directions[k]["dec"][f]))
        return [{"i": f, key: round(val(f), 3), "roles_active": int(active_n[f]), "label": labels[f]} for f in ids]

    dir_out = {k: {e: {"tracking": end_list(k, "primary", e), "aligned": end_list(k, "secondary", e)}
                   for e in ("low", "high")} for k in "xyz"}
    provenance = {
        "sae": {"repo": "google/gemma-scope-27b-pt-res", "path": SAE_REL.split("gemma-scope-27b-pt-res/")[1],
                "sha256": SAE_SHA256, "hook": "blocks.22.hook_resid_post", "trained_on": "gemma-2-27b (base)",
                "licence": "CC-BY-4.0"},
        "labels": {"source": "Neuronpedia bulk export, " + NP_SOURCE, **label_meta,
                   "feature_url": "https://www.neuronpedia.org/" + NP_SOURCE + "/{i}"},
        "role_vectors": "lu-christina/assistant-axis-vectors, gemma-2-27b layer 22 (instruction-tuned model)",
        "predictions_sha256": pred_sha,
        "caveats": [
            "The SAE was trained on the base model; the role vectors come from the instruction-tuned model.",
            "A role vector is a mean over many tokens. Encoding it with the SAE gives mostly generic features "
            "shared by all roles, so the catalogue lists features whose direction matches the role's offset "
            "from the average role instead, a method chosen after the pre-registered one failed.",
            "Labels were written automatically by another model from web text and can be wrong or vague.",
        ],
    }
    label_test = {
        "predictions": "data/label_test_predictions.json",
        "axes": axis_results,
        "axes_note": (f"The primary ranking had only {len(eligible)} features active in at least {MIN_ROLES} role "
                      "vectors (role vectors activate a median of "
                      f"{recon_report['active_features_per_role_median']} features each), so its high and low "
                      "lists are the same features in reverse order and the test is uninformative. The positive "
                      "control (the Assistant Axis) also failed under both rankings, so a failed end means 'not "
                      "confirmed by the labels', not 'wrong'."),
        "roles_preregistered": roles_pre,
        "roles_exploratory_offset_aligned": {**roles_expl, "note": (
            "Not pre-registered: the same keywords, scored on features aligned with each role's offset, a "
            "ranking chosen after seeing that the pre-registered one gave generic features.")},
    }
    # Neuronpedia states no licence for its label text, so labels go only into a gitignored local
    # file (web/data/labels_*.json). The committed outputs keep feature numbers and scores.
    used = set()

    def strip(o):
        if isinstance(o, dict):
            if "i" in o and "label" in o:
                used.add(int(o["i"]))
            feature = "i" in o   # drop label text from feature entries only
            return {k: strip(v) for k, v in o.items() if not (feature and k == "label")}
        if isinstance(o, list):
            return [strip(v) for v in o]
        return o

    summary = {"model": MODEL, "layer": LAYER, "reconstruction": recon_report, "provenance": provenance,
               "label_test": label_test, "directions": dir_out,
               "default_assistant": {"encoded": default_feats, "aligned": default_aligned},
               "generic_features": common_list}
    with open(os.path.join(ROOT, "data", f"sae_features_{MODEL}_L{LAYER}.json"), "w") as f:
        json.dump(strip(summary), f, indent=1, ensure_ascii=False)
    with open(os.path.join(ROOT, "data", f"sae_roles_{MODEL}_L{LAYER}.json"), "w") as f:
        json.dump(strip({"model": MODEL, "layer": LAYER, "provenance": provenance,
                         "default_assistant": {"encoded": default_feats, "aligned": default_aligned},
                         "generic_features": common_list, "roles": per_role}), f, ensure_ascii=False)

    # compact copy for the viewer
    def verdict(k, end):
        r = axis_results[k][end]["secondary"]
        return {"supported": r["supported"], "hits": r["hits"], "of": r["of"], "expected": r["expected"],
                "p": r["p_value"]}
    web = {"model": MODEL, "layer": LAYER, "source": NP_SOURCE,
           "feature_url": provenance["labels"]["feature_url"],
           "reconstruction": {k: recon_report[k] for k in ("variance_explained_between_roles", "offset_cosine_median",
                                                            "map_coordinate_correlation_after_reconstruction")},
           "caveats": provenance["caveats"],
           "directions": {k: {e: {"label": pred["axis_test"]["directions"][k][e]["label"], "verdict": verdict(k, e),
                                  "aligned": dir_out[k][e]["aligned"][:10]}
                              for e in ("low", "high")} for k in "xyz"},
           "tests": {"axes_note": label_test["axes_note"],
                     "roles_preregistered": {k: roles_pre[k] for k in ("passed", "of", "expected_by_chance", "p_value")},
                     "roles_exploratory": {k: roles_expl[k] for k in ("passed", "of", "expected_by_chance", "p_value")}},
           "generic": [f["i"] for f in common_list[:12]]}
    with open(os.path.join(ROOT, "web", "data", f"features_{MODEL}_L{LAYER}.json"), "w") as f:
        json.dump(strip(web), f, ensure_ascii=False, separators=(",", ":"))
    for r in list(axis_results.values()):
        for end in ("low", "high"):
            for meth in ("primary", "secondary"):
                used.update(r[end][meth]["matching_features"])
    for rt in (roles_pre, roles_expl):
        for d in rt["detail"].values():
            used.update(d["matching_features"])
    used.update(f["i"] for f in common_list)
    lab_out = {"source": "Neuronpedia, " + NP_SOURCE + " (automatic labels by " + ", ".join(label_meta["explainer_models"]) + ")",
               "note": "Local copy for this viewer only; not committed (no licence is stated for the label text).",
               "labels": {str(i): labels[i] for i in sorted(used) if i in labels}}
    with open(os.path.join(ROOT, "web", "data", f"labels_{MODEL}_L{LAYER}.json"), "w") as f:
        json.dump(lab_out, f, ensure_ascii=False, separators=(",", ":"))

    # report
    print(f"\nlabels: {label_meta}")
    print(f"primary ranking: {len(eligible)} eligible features; {len(common)} generic features left out of role lists")
    for k, r in axis_results.items():
        for end in ("low", "high"):
            p, s = r[end]["primary"], r[end]["secondary"]
            print(f"{k} {end:4s} {r[end]['label'][:40]:40s} primary {p['hits']:2d}/{p['of']} (exp {p['expected']:.1f}, "
                  f"p={p['p_value']:.2g}) {'SUPPORTED' if p['supported'] else 'no'} | secondary {s['hits']}/{s['of']} "
                  f"(exp {s['expected']:.1f}, opp {s['opposite_end_hits']}, p={s['p_value']:.2g}) "
                  f"{'SUPPORTED' if s['supported'] else 'no'}")
    for name, rt in (("pre-registered", roles_pre), ("exploratory", roles_expl)):
        print(f"roles {name}: {rt['passed']}/{rt['of']} passed, {rt['expected_by_chance']} expected by chance, "
              f"p={rt['p_value']:.2g}")
    print(f"{len(lab_out['labels'])} labels written to web/data/labels_{MODEL}_L{LAYER}.json (gitignored)")
    print(f"done in {time.time() - t0:.0f}s")

if __name__ == "__main__":
    main()
