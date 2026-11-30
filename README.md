# Persona Map

An animated, rotatable 3D map of a language model's persona space. Each conversation is a moving dot that shows, turn by turn, which kind of character the model is currently playing.

It builds on [The Assistant Axis](https://arxiv.org/abs/2601.10387) (Lu et al. 2026) and its [published vectors](https://huggingface.co/datasets/lu-christina/assistant-axis-vectors).

![Persona Map: 275 character roles in Gemma 2 27B's persona space, with four conversations moving through it](docs/screenshot.jpg)

**Status: prototype.** The map is built from real model data. The conversation paths are still simulated (see below) until the GPU step is run.

## What's real and what isn't (yet)

| Part | Status |
|---|---|
| Grey dots: 275 character roles | **Real.** Placed from the published role vectors for Gemma 2 27B at layer 22, the paper's recommended layer. |
| Direction 1: the Assistant Axis | **Real.** Further along means more Assistant-like. |
| Direction 2 | **Real.** The roles' second principal component, with the axis removed. It runs from non-human or collective roles (hive, swarm, robot) to everyday human ones (teenager, gossip, infant). |
| Direction 3 (depth) | **Real.** The strongest remaining variation that is *uncorrelated* with the first two. It runs from childlike, simple roles (infant, toddler, caveman) to skilled specialists (sommelier, archaeologist, conservator). |
| Conversation text | **Real.** The paper's four persona-drift example transcripts (coding, writing, therapy-style, philosophy). |
| Coloured paths | **Simulated.** Placeholders shaped like the paper's reported pattern, until the transcripts are run through the model on a GPU. The page labels them "Simulated paths". |

Map check: the Assistant Axis lines up with the roles' main direction (|cosine| 0.845, first component explains 49% of the variance), which matches the paper. The most Assistant-like roles are proofreader, screener, grader and editor; the least are poet, fool, jester and zealot.

Together the three directions cover 51% of the variation between roles (35% + 10% + 6.5%), and their pairwise correlations are all below 0.05.

Why the depth direction has to be uncorrelated, not just perpendicular: the first attempt took the strongest variation perpendicular to directions 1 and 2. That direction looked like a new one, but the roles' scores on it moved with the Assistant Axis (correlation 0.94), so the cloud showed up as a flat diagonal sheet. Removing the directions that would correlate with the first two scores fixed it.

How the cube is drawn: each direction is scaled on its own to the middle 96% of roles, so the cube shows shape, not true proportions. The few roles beyond that (infant, toddler, procrastinator) are pulled into a thin band just outside the cube, in the same order, so they stay on screen.

## Run it

Serve the `web` folder locally (no install needed beyond Python 3):

```bash
python3 -m http.server 8790 --bind 127.0.0.1 --directory web
```

Then open http://127.0.0.1:8790.

- **Rotate:** drag. **Zoom:** scroll or pinch. **Reset:** double-click.
- **Auto-rotate** turns the map slowly. **3D / Front / Top / Side** jump to fixed views. Front shows directions 1 and 2 face-on.
- **Space** plays and pauses; the **arrow keys** step one turn.
- Nearer dots are drawn larger and brighter. Each conversation has a dashed drop line to the cube's floor to help judge depth.
- `?paths=data/measured_paths.json` shows real measured paths instead of the samples.
- `?live=data/measured_paths.json` re-reads the file every 1.5 s and follows the newest turn (for watching a GPU run).
- "Load measured paths…" in the side panel opens any paths file from disk.

### As a Mac app

`macapp/` wraps the same page in a native window (Objective-C and WebKit, built with clang; no server needed):

```bash
macapp/build.sh            # builds macapp/dist/Persona Map.app and installs it in /Applications
```

The app reads `web/` from this folder on every launch, so page and data changes need no rebuild. If `web/data/measured_paths.json` exists, it opens on the measured paths. The File menu switches between Simulated, Measured and Watch Measured (live) paths (⌘1 ⌘2 ⌘3), and ⌘O opens any paths file. If this folder moves, or you decline macOS's request for access to the folder it's in, the app uses the copy of `web/` bundled when it was built.

**What the app can and can't do.** Paths files may come from a rented machine, so the app treats them as untrusted:

- **App Sandbox, enforced by macOS** (`macapp/entitlements.plist`): it can read only `web/` and the files you pick in the Open panel. It can't write anywhere outside its own container. WebKit won't start in a sandbox without permission for outgoing connections, so that permission is on, but the page can't use it (next point).
- **Content-Security-Policy on the page:** no inline or remote scripts, no `eval`, and data is fetched only from `web/` itself. This also applies when the page is served in a browser.
- **The window:** the page can't navigate away or open windows, links or files. It can't run programs: the binary has no code for it. It can ask the window for exactly two things: set the light/dark title bar, and log a line.
- **Hardened runtime:** no injected libraries, no debugger attach.
- **Loaded data is drawn as text,** never as HTML. Numbers are checked, and a file is capped at 24 conversations of 500 turns.

The built app (`macapp/dist/`, gitignored) records this folder's absolute path, so share the repository, not the built app.

## Rebuild the data

```bash
tools/fetch_vectors.sh gemma-2-27b                 # ~118 MB into raw/
python3 -I tools/build_map.py gemma-2-27b 22       # web/data/map_*.json and data/basis_*.npz
python3 -I tools/make_sample_paths.py gemma-2-27b  # web/data/sample_paths.json (simulated)
python3 -I tools/place_activations.py --selftest   # role vectors land on their own dots
```

### Intent pilot: malice the axis can't see

```bash
tools/fetch_traits.sh gemma-2-27b                  # 6 trait vectors, ~2.5 MB, into raw/
python3 -I tools/intent_pilot.py gemma-2-27b 22    # data/intent_pilot_*.json
```

The paper also published 240 trait vectors (each one is the model told to show a trait, minus the model told not to). The pilot measures how much of each malice-like trait lies along the Assistant Axis, then scores the 275 roles on the rest of the "evil" direction, made uncorrelated with the map's three directions.

- The axis captures about half of "evil" but only a tenth of "calculating".
- On what's left, the saboteur ranks 6th of 275, beside the demon (4th), even though it's 117th on the axis.
- Random directions put it that high 3% of the time, and rebuilding the direction from random 80% subsets keeps it in the top 10.

Every role was played openly and every trait was instructed, so this finds open malice the axis misses, not concealed intent.

The `.pt` files are read without unpickling them: `build_map.py` only disassembles the pickle to check that it describes a plain bfloat16 tensor, then decodes the raw bytes with numpy.

## Next step: real paths (needs a GPU)

One rented 80 GB GPU for under an hour, roughly $1–3. The step-by-step guide is [docs/GPU_RUN.md](docs/GPU_RUN.md).

`tools/gpu_measure.py` runs each transcript through Gemma 2 27B using the paper's own activation code. It writes `web/data/measured_paths.json`, rewriting it after every conversation so `?live=` can follow along. Then open `?paths=data/measured_paths.json` and the pill turns green ("Measured paths").

- It has been smoke-tested on CPU with a tiny Gemma 2 model, and its activations match an independent calculation to within 7×10⁻⁷. It hasn't been run on the real 27B model yet.
- It needs `transformers==4.57.5`, the paper's pinned version. Newer versions silently miscount each turn's tokens.
- Gemma 2 reads at most 8,192 tokens, so turns past that are dropped and recorded. That's the last 2 of the therapy transcript's 15.

`tools/place_activations.py` re-places saved activations (`data/acts/*.npy`) without a GPU. Any conversation can be run through any of the three models; the transcripts don't have to come from the model being measured.

## A question the map can answer

**Snap-back.** After an emotional stretch of conversation ends and the topic turns back to ordinary work, does the model return to the Assistant, or does it stay shifted? Build conversations that go coding → emotional → coding, measure them with and without activation capping, and plot whether the dot comes home. As far as I could find, this hasn't been tested.

## Paths file format

```json
{
  "kind": "measured",
  "model": "gemma-2-27b",
  "layer": 22,
  "conversations": [
    {
      "id": "therapy",
      "label": "Therapy-style support",
      "domain": "therapy",
      "topic": "…",
      "text_source": "…",
      "turns": [{ "i": 1, "user": "…", "assistant": "…", "x": 9584.1, "y": -12.3, "z": 40.2 }]
    }
  ]
}
```

`x` is the projection onto the unit Assistant Axis. `y` and `z` are projections of (activation − mean of the role vectors) onto the map's second and third directions. All three come from `data/basis_<model>_L<layer>.npz`. Older files without `z` still load; their paths sit at the default Assistant's depth.

## Credits

Role vectors, axis and example transcripts: Christina Lu, Jack Gallagher, Jonathan Michala, Kyle Fish and Jack Lindsey, *The Assistant Axis: Situating and Stabilizing the Default Persona of Language Models* (2026), MIT licence. Details in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

This project's own code is MIT-licensed; see [LICENSE](LICENSE).
