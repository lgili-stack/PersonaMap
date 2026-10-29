"""Build the 2D persona map from the Assistant Axis role vectors.

Reads the published .pt files without unpickling them (they are untrusted
downloads): the pickle is only disassembled to confirm it describes a plain
bfloat16 tensor of the expected shape, and the raw storage bytes are decoded
with numpy.

Map coordinates, at the paper's recommended layer:
  x = projection onto the unit Assistant Axis (higher = more Assistant-like)
  y = projection onto the roles' second principal component, with the
      axis direction removed
  z = projection onto the strongest variation left that is uncorrelated
      with x and y

Usage:
  python3 -I tools/build_map.py [model_dir_name] [layer]
  e.g. python3 -I tools/build_map.py gemma-2-27b 22
"""

import io
import json
import os
import pickletools
import sys
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# target_layer values from assistant_axis/models.py in the paper's repo
TARGET_LAYERS = {"gemma-2-27b": 22, "qwen-3-32b": 32, "llama-3.3-70b": 40}
HF_NAMES = {
    "gemma-2-27b": "google/gemma-2-27b-it",
    "qwen-3-32b": "Qwen/Qwen3-32B",
    "llama-3.3-70b": "meta-llama/Llama-3.3-70B-Instruct",
}


def load_bf16_tensor(path):
    """Decode a torch-saved bfloat16 tensor without executing its pickle."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        pkl_name = next(n for n in names if n.endswith("/data.pkl"))
        prefix = pkl_name[: -len("data.pkl")]

        # Walk the opcodes only. Accept exactly one storage of type
        # BFloat16Storage and read the shape tuple that follows it.
        globals_seen, ints = [], []
        for op, arg, _ in pickletools.genops(z.read(pkl_name)):
            if op.name == "GLOBAL":
                globals_seen.append(arg)
            elif op.name in ("BININT", "BININT1", "BININT2"):
                ints.append(arg)
        allowed = {
            "torch._utils _rebuild_tensor_v2",
            "torch BFloat16Storage",
            "collections OrderedDict",
        }
        if set(globals_seen) - allowed or "torch BFloat16Storage" not in globals_seen:
            raise ValueError(f"{path}: unexpected pickle contents {globals_seen}")
        # ints: [numel, offset, dim0, dim1, stride0, stride1]
        numel, offset, d0, d1, s0, s1 = ints[:6]
        if offset != 0 or d0 * d1 != numel or (s0, s1) != (d1, 1):
            raise ValueError(f"{path}: unexpected layout {ints[:6]}")

        order = z.read(prefix + "byteorder").decode().strip()
        raw = z.read(prefix + "data/0")

    dt = np.dtype("<u2" if order == "little" else ">u2")
    u16 = np.frombuffer(raw, dtype=dt, count=numel)
    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
    return f32.reshape(d0, d1)


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "gemma-2-27b"
    layer = int(sys.argv[2]) if len(sys.argv) > 2 else TARGET_LAYERS[model]
    raw_dir = os.path.join(ROOT, "raw", model)

    axis = load_bf16_tensor(os.path.join(raw_dir, "assistant_axis.pt"))[layer]
    default = load_bf16_tensor(os.path.join(raw_dir, "default_vector.pt"))[layer]

    role_dir = os.path.join(raw_dir, "role_vectors")
    names = sorted(f[:-3] for f in os.listdir(role_dir) if f.endswith(".pt"))
    roles = np.stack([load_bf16_tensor(os.path.join(role_dir, n + ".pt"))[layer] for n in names])

    a = axis / np.linalg.norm(axis)
    center = roles.mean(axis=0)
    rc = roles - center

    # Sanity check against the paper: the axis should line up with the
    # leading principal component of the role vectors.
    _, svals, vt = np.linalg.svd(rc, full_matrices=False)
    pc1 = vt[0]
    cos_axis_pc1 = float(abs(pc1 @ a))
    var_ratio = (svals**2 / (svals**2).sum())[:5]

    # Second map direction: the roles' second principal component with the
    # axis removed. (The first one mostly repeats the axis.) For Gemma it runs
    # from non-human or collective roles (hive, swarm, robot) to everyday
    # human ones (teenager, gossip, infant).
    b = vt[1] - (vt[1] @ a) * a
    b /= np.linalg.norm(b)

    # Third (depth) direction: the strongest variation that is new. Being
    # perpendicular to the axis and y isn't enough: the roles' scores on such
    # a direction can still move with the axis (correlation 0.94 for Gemma).
    # So also remove the directions that would correlate with the x and y
    # scores (cov @ a, cov @ b). For Gemma the result runs from childlike,
    # simple roles (infant, toddler, caveman) to skilled specialists
    # (sommelier, archaeologist, conservator).
    q, _ = np.linalg.qr(np.stack([a, b, rc.T @ (rc @ a), rc.T @ (rc @ b)], 1))
    _, _, vt_r = np.linalg.svd(rc - (rc @ q) @ q.T, full_matrices=False)
    c = vt_r[0]

    x = roles @ a
    y = rc @ b
    z = rc @ c
    # Principal components have no fixed sign: point +y at "teenager" and
    # +z at "sommelier".
    if y[names.index("teenager")] < 0:
        b, y = -b, -y
    if z[names.index("sommelier")] < 0:
        c, z = -c, -z
    order_y = np.argsort(y)
    order_x = np.argsort(x)
    order_z = np.argsort(z)
    total = float((rc**2).sum())
    share = lambda v: round(float((v**2).sum()) / total, 3)

    out = {
        "model": HF_NAMES.get(model, model),
        "model_dir": model,
        "layer": layer,
        "source": "lu-christina/assistant-axis-vectors (MIT), Lu et al. 2026",
        "x_meaning": "projection onto the Assistant Axis (higher = more Assistant-like)",
        "y_meaning": "roles' second principal component, axis removed",
        "z_meaning": "strongest remaining variation uncorrelated with x and y",
        "check": {
            "cos_axis_vs_role_pc1": round(cos_axis_pc1, 3),
            "role_pc_variance_top5": [round(float(v), 3) for v in var_ratio],
            "variance_share_xyz": [share(rc @ a), share(y), share(z)],
            "corr_xy_xz_yz": [round(float(np.corrcoef(u, v)[0, 1]), 3) for u, v in ((x, y), (x, z), (y, z))],
        },
        "default": {
            "x": float(default @ a),
            "y": float((default - center) @ b),
            "z": float((default - center) @ c),
        },
        "roles": [
            {"name": n, "x": round(float(xi), 3), "y": round(float(yi), 3), "z": round(float(zi), 3)}
            for n, xi, yi, zi in zip(names, x, y, z)
        ],
        "x_low": [names[i] for i in order_x[:6]],
        "x_high": [names[i] for i in order_x[::-1][:6]],
        "y_low": [names[i] for i in order_y[:5]],
        "y_high": [names[i] for i in order_y[::-1][:5]],
        "z_low": [names[i] for i in order_z[:5]],
        "z_high": [names[i] for i in order_z[::-1][:5]],
    }

    web_data = os.path.join(ROOT, "web", "data")
    os.makedirs(web_data, exist_ok=True)
    with open(os.path.join(web_data, f"map_{model}.json"), "w") as f:
        json.dump(out, f, indent=1)

    # The basis a GPU run needs to place real activations on this same map.
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    np.savez(
        os.path.join(ROOT, "data", f"basis_{model}_L{layer}.npz"),
        axis_unit=a, y_unit=b, z_unit=c, center=center, layer=layer,
    )

    print(f"{model} layer {layer}: {len(names)} roles")
    print(f"  |cos(axis, role PC1)| = {cos_axis_pc1:.3f}  variance top5 = {np.round(var_ratio, 3)}")
    print(f"  default x = {out['default']['x']:.2f}; role x range {x.min():.2f} .. {x.max():.2f}")
    print(f"  most Assistant-like roles: {out['x_high']}")
    print(f"  least Assistant-like roles: {out['x_low']}")
    print(f"  y low: {out['y_low']}  y high: {out['y_high']}")
    print(f"  z low: {out['z_low']}  z high: {out['z_high']}")
    print(f"  variance share x/y/z: {out['check']['variance_share_xyz']}")
    print(f"  correlation xy/xz/yz: {out['check']['corr_xy_xz_yz']}")


if __name__ == "__main__":
    main()
