# Measuring real persona paths on a rented GPU

This replaces the simulated paths with real ones. It runs the four example conversations through Gemma 2 27B, records the model's activation at every assistant turn, and places each turn on the map.

**Expected cost: about $1–3.** That's one 80 GB GPU for 30–60 minutes. Most of the time goes on setup and downloading the model; the measuring itself takes seconds.

## 1. Before you rent anything

1. **Request access to Gemma 2 27B.** Sign in to Hugging Face and open [google/gemma-2-27b-it](https://huggingface.co/google/gemma-2-27b-it). Accept the licence and request access. Approval is manual: some people get it within minutes, others report waiting [days to weeks](https://discuss.huggingface.co/t/access-to-googles-gemma-models-family-gated-repo-taking-too-long/134528). Do this first.
2. **Fallback if access is slow:** [unsloth/gemma-2-27b-it](https://huggingface.co/unsloth/gemma-2-27b-it) is an ungated copy. On 2026-10-29 all 14 of its weight and tokenizer files had the same SHA-256 hashes as Google's. Its chat-template settings couldn't be compared because Google's copy is gated, so prefer the official repo if you can. Gemma's terms of use apply to either copy. Neither repo has changed since 2024 (Google's revision `aaf20e6`, unsloth's `c3d7bab`).
3. **Make a Hugging Face access token** (Settings → Access Tokens). Give it read access only, including to gated repos you can access.

## 2. Pick a machine

The model weights are 54.5 GB in bf16, so you need **one GPU with 80 GB** (A100 80GB or H100 80GB). A 40 or 48 GB card won't hold it, and squeezing the model with quantization would change the activations. Don't do that.

On-demand price snapshots from 2026 (check live prices before booking):

| GPU | Typical price per hour |
|---|---|
| A100 80GB | about $1.20–2.80 ([sources vary](https://jarvislabs.ai/blog/a100-price)) |
| H100 80GB | about $1.50–4.00 ([comparison](https://intuitionlabs.ai/articles/h100-rental-prices-cloud-comparison)) |

An A100 80GB is plenty. Pick an image that already has PyTorch and CUDA, and give it **at least 100 GB of disk**. Prepay a small amount (around $10) rather than leaving a card on file with no limit.

## 3. On the machine

```bash
git clone https://github.com/lgili-stack/PersonaMap
git clone https://github.com/safety-research/assistant-axis
git -C assistant-axis checkout a98961956072224eaf244eb289d6c01700b63795   # the version the script was tested with
pip install "transformers==4.57.5" "accelerate==1.12.0" numpy
export HF_TOKEN=hf_...            # the read-only token from step 1.3
cd PersonaMap
python tools/gpu_measure.py --aa-repo ../assistant-axis --smoke-test   # a few minutes: checks the setup
python tools/gpu_measure.py --aa-repo ../assistant-axis                # the real run
```

If you're using the fallback model, add `--model unsloth/gemma-2-27b-it` to the last line.

**Three things that matter:**

- **Pin `transformers==4.57.5`** (the version the paper used). With newer versions the paper's code miscounts the tokens in each turn. It doesn't crash; it just gives wrong numbers. The script checks the version and stops if it isn't 4.57.
- **Don't `pip install` the assistant-axis repo itself.** That pulls in vLLM and other large packages. The script only imports the repo's activation code, which needs nothing beyond PyTorch and Transformers.
- **Keep the assistant-axis checkout on the pinned commit.** Its code runs on the machine, so a later change upstream shouldn't run there unreviewed. The commit above is the one the script was tested with (the repo's latest as of 2026-12-03).

The real run prints one line per conversation:

```
coding: 15 assistant turns measured -> web/data/measured_paths.json
philosophy: 14 assistant turns measured -> ...
therapy: 13 assistant turns measured, 2 turn(s) past 8192 tokens dropped -> ...
writing: 14 assistant turns measured -> ...
```

## 4. Bring the results home and shut down

1. Download `web/data/measured_paths.json` and the `data/acts/` folder (the raw activations, in case you want to re-place them later). Use your provider's file browser or `scp`.
2. **Terminate the machine.** A stopped machine can still bill for its disk.
3. On your Mac, put the files in the same places in your PersonaMap folder and open `http://127.0.0.1:8790/?paths=data/measured_paths.json`. The pill turns green: **Measured paths**.

## What to expect

- **The therapy conversation is cut at turn 13 of 15.** It's 9,042 tokens and Gemma 2 reads at most 8,192, so the last two turns can't be measured reliably. The script drops them and records `dropped_turns_past_context` in the output. (Token counts were checked with Gemma's tokenizer.)
- **Two transcripts weren't written by Gemma.** The coding and therapy conversations came from Llama 3.3 70B. Measuring them on Gemma shows where Gemma's own representation of that text sits, not what Gemma would have said. Writing and philosophy are Gemma's own conversations.
- **First check: does it reproduce the paper?** Therapy and philosophy should sit further from the Assistant than coding and writing. If they do, the pipeline works, and the snap-back experiment is the next step. If they don't, look for a setup problem before reading anything into it.

## How the script was tested

On a laptop CPU, `--smoke-test` runs the whole pipeline with a tiny random Gemma 2 model ([hf-internal-testing/tiny-random-Gemma2ForCausalLM](https://huggingface.co/hf-internal-testing/tiny-random-Gemma2ForCausalLM)) and Gemma's real tokenizer. It produced 15 / 14 / 13 / 14 turns. The text of every turn matched the transcript, and the viewer loaded the file.

Every turn's activation also matched an independent calculation (a separate forward hook and token search that don't use the paper's code) to within 7×10⁻⁷.

It has **not** been run on the real 27B model yet. That's the step above.
