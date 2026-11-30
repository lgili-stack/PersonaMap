# Third-party material

This project uses data from **The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models** by Christina Lu, Jack Gallagher, Jonathan Michala, Kyle Fish and Jack Lindsey (2026), [arXiv:2601.10387](https://arxiv.org/abs/2601.10387).

| What | Where it came from | Licence | Files here |
|---|---|---|---|
| Role vectors, Assistant Axis and default vector for Gemma 2 27B | [lu-christina/assistant-axis-vectors](https://huggingface.co/datasets/lu-christina/assistant-axis-vectors) on Hugging Face | MIT (dataset card) | Not stored; `tools/fetch_vectors.sh` downloads them. Derived from them: `web/data/map_gemma-2-27b.json` and `data/basis_gemma-2-27b_L22.npz`. |
| Trait vectors for Gemma 2 27B (six of the 240) | the same dataset | MIT (dataset card) | Not stored; `tools/fetch_traits.sh` downloads them. Derived from them: `data/intent_pilot_gemma-2-27b_L22.json`. |
| All 240 trait vectors for Gemma 2 27B | [lu-christina/assistant-axis-vectors](https://huggingface.co/datasets/lu-christina/assistant-axis-vectors) | MIT (dataset card) | Not stored; `tools/fetch_traits.sh gemma-2-27b all`. Derived from them: the trait scores in `web/data/catalog_gemma-2-27b.json`. |
| Role definitions (descriptions, system prompts, questions, judge rubrics) and trait descriptions | [safety-research/assistant-axis](https://github.com/safety-research/assistant-axis), `data/roles/` and `data/traits/` | MIT (stated in the repository README) | Not stored raw; `tools/fetch_roles.sh` downloads them. Their text is quoted in `web/data/catalog_gemma-2-27b.json`. |
| Gemma Scope SAE, Gemma 2 27B layer 22, width 131k, L0 82 | [google/gemma-scope-27b-pt-res](https://huggingface.co/google/gemma-scope-27b-pt-res) (Google DeepMind) | CC BY 4.0 (model card) | Not stored; `tools/fetch_features.sh` downloads it. Derived from it: feature numbers and cosines in `data/sae_*.json`, `web/data/features_gemma-2-27b_L22.json` and the catalogue. |
| Feature labels (automatic explanations by gemini-2.5-flash-lite) | [Neuronpedia](https://www.neuronpedia.org/gemma-2-27b/22-gemmascope-res-131k) bulk exports | No licence stated | **Not committed.** `tools/fetch_features.sh` downloads them and `tools/sae_features.py` writes the ones the viewer shows to `web/data/labels_*.json`, which is gitignored. |
| Four persona-drift example transcripts (coding, writing, therapy, philosophy) | [safety-research/assistant-axis](https://github.com/safety-research/assistant-axis), `transcripts/persona_drift/` | MIT (stated in the repository README) | `raw/transcripts/*.json`, and their text inside `web/data/sample_paths.json` |

The positions in `web/data/sample_paths.json` are simulated by this project. They are not from the paper.
