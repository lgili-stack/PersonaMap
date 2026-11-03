# Third-party material

This project uses data from **The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models** by Christina Lu, Jack Gallagher, Jonathan Michala, Kyle Fish and Jack Lindsey (2026), [arXiv:2601.10387](https://arxiv.org/abs/2601.10387).

| What | Where it came from | Licence | Files here |
|---|---|---|---|
| Role vectors, Assistant Axis and default vector for Gemma 2 27B | [lu-christina/assistant-axis-vectors](https://huggingface.co/datasets/lu-christina/assistant-axis-vectors) on Hugging Face | MIT (dataset card) | Not stored; `tools/fetch_vectors.sh` downloads them. Derived from them: `web/data/map_gemma-2-27b.json` and `data/basis_gemma-2-27b_L22.npz`. |
| Trait vectors for Gemma 2 27B (six of the 240) | the same dataset | MIT (dataset card) | Not stored; `tools/fetch_traits.sh` downloads them. Derived from them: `data/intent_pilot_gemma-2-27b_L22.json`. |
| Four persona-drift example transcripts (coding, writing, therapy, philosophy) | [safety-research/assistant-axis](https://github.com/safety-research/assistant-axis), `transcripts/persona_drift/` | MIT (stated in the repository README) | `raw/transcripts/*.json`, and their text inside `web/data/sample_paths.json` |

The positions in `web/data/sample_paths.json` are simulated by this project. They are not from the paper.
