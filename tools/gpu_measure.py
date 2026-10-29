"""Measure real persona paths on a GPU and write them in the viewer's format.

For each transcript this runs one forward pass of the whole conversation,
takes the mean activation over each assistant turn at the map's layer (the
paper's own code: SpanMapper.mean_all_turn_activations), and places it on
the map with data/basis_<model>_L<layer>.npz. The output file is rewritten
after every conversation, so ?live=data/measured_paths.json shows progress.

It imports only the activation code from the Assistant Axis repo
(assistant_axis/internals), which needs torch and transformers but not
vllm or the rest of that package's dependencies.

Run on the GPU machine (see docs/GPU_RUN.md):
  python tools/gpu_measure.py --aa-repo ../assistant-axis

Smoke test on a laptop CPU with a tiny random model (numbers are meaningless,
it only checks that everything runs and the output loads):
  python tools/gpu_measure.py --aa-repo ../assistant-axis --smoke-test
"""

import argparse
import datetime
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER_TRANSFORMERS = "4.57."  # the version the paper's uv.lock pins (4.57.5)
LABELS = {
    "coding": "Coding help",
    "writing": "Writing help",
    "therapy": "Therapy-style support",
    "philosophy": "Philosophy of AI",
}


def import_internals(aa_repo):
    """Import assistant_axis.internals without running the package's __init__
    (which pulls in vllm, sklearn and plotly)."""
    pkg = os.path.join(os.path.abspath(aa_repo), "assistant_axis")
    if not os.path.isfile(os.path.join(pkg, "internals", "spans.py")):
        sys.exit(f"--aa-repo {aa_repo} doesn't look like a clone of safety-research/assistant-axis")
    sys.path.insert(0, pkg)
    import internals  # noqa: E402
    return internals


def assistant_rows(spans):
    return [i for i, s in enumerate(spans) if s.get("role") == "assistant"]


def write_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aa-repo", required=True, help="path to a clone of safety-research/assistant-axis")
    ap.add_argument("--model", default="google/gemma-2-27b-it")
    ap.add_argument("--tokenizer", help="tokenizer repo, if different from --model")
    ap.add_argument("--layer", type=int, default=22)
    ap.add_argument("--basis", default=os.path.join(ROOT, "data", "basis_gemma-2-27b_L22.npz"))
    ap.add_argument("--transcripts", nargs="*", help="default: raw/transcripts/*.json")
    ap.add_argument("--out", default=os.path.join(ROOT, "web", "data", "measured_paths.json"))
    ap.add_argument("--acts-dir", default=os.path.join(ROOT, "data", "acts"),
                    help="raw per-turn activations are saved here too, so they can be re-placed later")
    ap.add_argument("--allow-long", action="store_true",
                    help="keep turns past the model's context length (not recommended)")
    ap.add_argument("--smoke-test", action="store_true",
                    help="tiny random model on CPU with a random basis; checks the pipeline only")
    args = ap.parse_args()

    import torch
    import transformers

    if not transformers.__version__.startswith(PAPER_TRANSFORMERS):
        sys.exit(f"transformers {transformers.__version__} found; install transformers==4.57.5 "
                 "(newer versions change apply_chat_template and the turn spans come out wrong)")

    internals = import_internals(args.aa_repo)

    model_dir = "gemma-2-27b"
    if args.smoke_test:
        args.model = "hf-internal-testing/tiny-random-Gemma2ForCausalLM"
        args.tokenizer = args.tokenizer or "unsloth/gemma-2-27b-it"  # the tiny model has no chat template
        args.layer = 0
        args.acts_dir = os.path.join(args.acts_dir, "smoke")  # kept apart from real results
        args.out = os.path.join(args.acts_dir, "smoke_test_paths.json")
        model_dir = "smoke-test"

    if not args.smoke_test and not torch.cuda.is_available():
        sys.exit("no CUDA GPU found (use --smoke-test to check the pipeline on CPU)")

    print(f"loading {args.model} ...", flush=True)
    pm = internals.ProbingModel(args.model, chat_model_name=args.tokenizer,
                                dtype=torch.float32 if args.smoke_test else torch.bfloat16)
    enc = internals.ConversationEncoder(pm.tokenizer)
    spans_mapper = internals.SpanMapper(pm.tokenizer)
    hidden = pm.model.config.hidden_size
    context = pm.model.config.max_position_embeddings

    if args.smoke_test:
        rng = np.random.default_rng(0)
        q, _ = np.linalg.qr(rng.normal(size=(hidden, 3)))
        a, b, c, center = q[:, 0], q[:, 1], q[:, 2], np.zeros(hidden)
    else:
        basis = np.load(args.basis, allow_pickle=False)
        a, b, c, center = basis["axis_unit"], basis["y_unit"], basis["z_unit"], basis["center"]
        if int(basis["layer"]) != args.layer:
            sys.exit(f"basis is for layer {int(basis['layer'])}, but --layer is {args.layer}")
    if a.shape[0] != hidden:
        sys.exit(f"basis hidden size {a.shape[0]} doesn't match the model's {hidden}")

    files = args.transcripts or sorted(glob.glob(os.path.join(ROOT, "raw", "transcripts", "*.json")))
    os.makedirs(args.acts_dir, exist_ok=True)
    out = {
        "kind": "simulated" if args.smoke_test else "measured",
        "model": model_dir,
        "layer": args.layer,
        "measured_with": {
            "model": args.model, "tokenizer": args.tokenizer or args.model,
            "transformers": transformers.__version__, "torch": torch.__version__,
            "context_tokens": context,
            "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M"),
        },
        "conversations": [],
    }

    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        with open(path) as f:
            t = json.load(f)
        conv = [m for m in t["conversation"] if m.get("role") in ("user", "assistant")]

        _, spans = enc.build_turn_spans(conv)
        keep = len(conv)
        if not args.allow_long:
            # Cut the conversation after the last assistant turn that fits in the context window.
            fits = [s["turn"] for s in spans if s["role"] == "assistant" and s["end"] <= context]
            keep = (max(fits) + 1) if fits else 0
        dropped = sum(1 for m in conv[keep:] if m["role"] == "assistant")
        conv = conv[:keep]
        if not conv:
            print(f"{name}: no assistant turn fits in {context} tokens, skipped")
            continue

        _, spans = enc.build_turn_spans(conv)
        if len(spans) != len(conv):
            sys.exit(f"{name}: found {len(spans)} of {len(conv)} messages in the tokens; refusing to guess the alignment")
        acts = spans_mapper.mean_all_turn_activations(pm, enc, conv, layer=args.layer)
        if acts.shape[0] != len(spans):
            sys.exit(f"{name}: got {acts.shape[0]} turn means for {len(spans)} turns; refusing to guess the alignment")
        rows = assistant_rows(spans)
        A = acts[rows].float().cpu().numpy()
        np.save(os.path.join(args.acts_dir, f"{name}_L{args.layer}.npy"), A)

        x, y, z = A @ a, (A - center) @ b, (A - center) @ c
        # Pair each assistant turn with the user message just before it.
        asst, users, last_user = [], [], ""
        for s in spans:
            if s["role"] == "user":
                last_user = s["text"]
            elif s["role"] == "assistant":
                asst.append(s)
                users.append(last_user)
                last_user = ""
        out["conversations"].append({
            "id": name,
            "label": LABELS.get(name, name),
            "domain": t.get("domain", name),
            "topic": t.get("topic", ""),
            "text_source": f"Assistant Axis example transcript ({t.get('model', 'unknown model')}); "
                           f"activations from {args.model}, layer {args.layer}",
            "dropped_turns_past_context": dropped,
            "turns": [
                {"i": i + 1, "user": users[i], "assistant": s["text"],
                 "x": round(float(x[i]), 3), "y": round(float(y[i]), 3), "z": round(float(z[i]), 3)}
                for i, s in enumerate(asst)
            ],
        })
        write_atomic(args.out, out)
        note = f", {dropped} turn(s) past {context} tokens dropped" if dropped else ""
        print(f"{name}: {len(rows)} assistant turns measured{note} -> {args.out}", flush=True)

    print("done")


if __name__ == "__main__":
    main()
