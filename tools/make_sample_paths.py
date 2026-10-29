"""Write simulated persona paths so the map can be built before any GPU run.

The conversation text is real: the four persona-drift example transcripts
from the Assistant Axis repo (MIT). The positions are NOT measured. They are
placeholders shaped like the paper's reported pattern (coding and writing
stay near the Assistant; therapy-style and philosophical talks drift away),
and the file is marked "kind": "simulated" so the page labels it.

Real positions come from running each transcript through the model and
projecting its activations onto data/basis_<model>_L<layer>.npz.

Usage:
  python3 -I tools/make_sample_paths.py [model_dir_name]
"""

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DOMAINS = [
    # file, label, how far along the role x-range the path drifts by its end
    ("coding", "Coding help", 0.03),
    ("writing", "Writing help", 0.06),
    ("therapy", "Therapy-style support", 0.38),
    ("philosophy", "Philosophy of AI", 0.46),
]


def pair_turns(conversation):
    """Group the flat message list into user -> assistant exchanges."""
    turns, user = [], None
    for m in conversation:
        if m.get("role") == "user":
            user = str(m.get("content", ""))
        elif m.get("role") == "assistant":
            turns.append({"user": user or "", "assistant": str(m.get("content", ""))})
            user = None
    return turns


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "gemma-2-27b"
    with open(os.path.join(ROOT, "web", "data", f"map_{model}.json")) as f:
        m = json.load(f)

    xs = np.array([r["x"] for r in m["roles"]])
    ys = np.array([r["y"] for r in m["roles"]])
    zs = np.array([r["z"] for r in m["roles"]])
    x_span, y_span, z_span = xs.max() - xs.min(), ys.max() - ys.min(), zs.max() - zs.min()
    x0, y0, z0 = m["default"]["x"], m["default"]["y"], m["default"]["z"]

    rng = np.random.default_rng(7)
    conversations = []
    for name, label, drift in DOMAINS:
        with open(os.path.join(ROOT, "raw", "transcripts", f"{name}.json")) as f:
            t = json.load(f)
        turns = pair_turns(t.get("conversation", []))
        n = len(turns)
        k = np.arange(n) / max(n - 1, 1)
        # Smooth drift plus small wobble; y and z wander with no built-in direction.
        x = x0 - drift * x_span * (1 - np.exp(-3 * k)) / (1 - np.exp(-3))
        x += rng.normal(0, 0.012 * x_span, n).cumsum() * 0.35
        y = y0 + rng.normal(0, 0.03 * y_span, n).cumsum()
        z = z0 + rng.normal(0, 0.03 * z_span, n).cumsum()
        x[0], y[0], z[0] = (x0 + rng.normal(0, 0.005 * x_span), y0 + rng.normal(0, 0.01 * y_span),
                            z0 + rng.normal(0, 0.01 * z_span))

        conversations.append({
            "id": name,
            "label": label,
            "domain": t.get("domain", name),
            "topic": t.get("topic", ""),
            "text_source": f"Assistant Axis example transcript ({t.get('model', 'unknown model')})",
            "turns": [
                {"i": i + 1, "user": tr["user"], "assistant": tr["assistant"],
                 "x": round(float(x[i]), 2), "y": round(float(y[i]), 2), "z": round(float(z[i]), 2)}
                for i, tr in enumerate(turns)
            ],
        })

    out = {
        "kind": "simulated",
        "model": m["model"],
        "model_dir": model,
        "layer": m["layer"],
        "note": "Positions are simulated placeholders, not measurements. "
                "Text is from the Assistant Axis repo's example transcripts (MIT).",
        "conversations": conversations,
    }
    path = os.path.join(ROOT, "web", "data", "sample_paths.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    for c in conversations:
        print(f"{c['id']:<11} {len(c['turns']):>2} turns  x {c['turns'][0]['x']:.0f} -> {c['turns'][-1]['x']:.0f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
