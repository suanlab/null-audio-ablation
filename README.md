# Interpreting Null Audio Ablations

Code, preregistration, and per-cell predictions for *"Interpreting Null Audio Ablations:
System-Level Controls and Their Limits"* (submitted to IEEE Transactions on Audio, Speech
and Language Processing).

## What the paper argues

The standard test of whether an audio-visual LLM uses sound is to replace the audio with
silence and report the accuracy drop, `Δ_A`. A near-zero `Δ_A` is read as the model
ignoring what it hears. At least three different situations produce that number:

1. **Not delivered** — the audio never reached the model in a usable form.
2. **Delivered but not fused** — audio alone changes the answers, and it adds nothing once
   vision is present.
3. **Redundant benchmark** — either channel alone nearly solves the task.

The paper studies what two controls add: a blank-video *delivery control*, and an item-level
split of the clean-input gain (answers audio alone supplies and vision alone misses, checked
against the same count under a null), each read against both silence and shuffled audio.
They **constrain** which reading applies; they do not identify the cause, and some cells stay
undetermined or depend on the null.

Two systems on the same Whisper encoder family gain −0.33 and +22.33 pp from audio delivery on
the same music items (also when both get the same blank stimulus), so the encoder family does
not predict whether audio changes the answers. On speech no difference between them is
detected, and the paper does not claim equivalence. Where the delivery gain is null, answers
still change between real and silent audio, so audio reaches the output.

## What is here

| Path | Contents |
|---|---|
| `src/videollm/` | Estimands, video-cluster bootstrap, visual degradation, answer matching |
| `scripts/` | Grid runners, aggregation, figure and macro generation, encoder probes |
| `eval_results/` | Per-item predictions for every evaluation cell the paper cites |
| `splits/` | Pilot and held-out confirmation splits, with manifests and SHA-256 provenance |
| `preregistration.md` | Frozen preregistration with dated, append-only amendments |
| `tests/` | Regression tests, several of which encode harness bugs found during this work |

Four defects in the third model's adapter are worth naming, because **every one produced
well-formed output**: a missing audio block in the conversation, so the chat template
emitted no audio placeholder and the waveform was never referenced by any token position;
a superseded benchmark subset; a video token budget sized against a context four times the
checkpoint's, which overflowed silently because the tokenizer warns once per process; and a
pixel-range assumption that meant the visual-degradation axis had never run. The first is
the instructive one: byte-identical output across audio conditions is exactly what a model
that ignores audio produces under greedy decoding, and only the delivery control told the
two apart. `tests/test_qwen_audio_context_contract.py` pins the first and third so they
cannot return silently; `eval_results/QWENOMNI_STALE.md` marks the cells they produced.

`scripts/make_crossover_figures.py` regenerates every figure and every tabulated value in
the manuscript from the files in `eval_results/`, emitting the macro file the paper cites
rather than digits typed by hand. A handful of in-text quantities (answer-diversity
percentages, audio-coverage fractions) are computed outside that script and are not
covered by it. The numbers were produced under `requirements-frozen.txt`, an exact
`pip list --format=freeze` of the analysis environment; the looser bounds in `pyproject.toml`
are for installation, not reproduction.

Checks added before submission, all exploratory:

- **Whole-track rerun of the third system.** The Qwen2.5-Omni adapter fed the model the first 30 s
  of each track; an earlier draft said it received the whole track. The four estimand conditions were
  rerun with `QWEN_AUDIO_SECONDS=full` and silence matched to each item's length
  (`scripts/run_qwen_fulltrack.sh`, `eval_results/*_qwenomni_fulltrack_*.json`). The delivery gain is
  unchanged: +0.00 pp [−3.03, +3.03] on music and +1.00 pp [−2.61, +4.45] on speech, and no reading
  changes.
- **Shuffled audio for the third system** (`eval_results/shuf_poscontrol_cmss_*_qwenomni.json`).
  These cells split its music delivery gain into de-degeneration (+2.00 pp) and content
  (+20.33 pp).
- **Encoder weights against Whisper-large-v3** (`scripts/check_encoder_weights.py`).
  video-SALMONN 2+'s encoder is bit-identical in bf16. Qwen2.5-Omni's tower was trained from
  that initialisation (relative difference 0.65).
- **Instrument probe on matched input** (`scripts/run_encoder_probe_matched.py`). All three encoders
  get the same first 30 s, with paired intervals over clips: BEATs 54.6 %, Qwen2.5-Omni tower
  49.4 %, Whisper-large-v3 35.7 %. The ordering holds on the 682 clips whose label comes from an
  audio-visual question.
- **Item-level split** of the clean-input gain (recovered, synergy, lost), with the selection
  headroom checked against its blank-channel floor, computed in `make_crossover_figures.py`.
- **The registered Holm family** (`scripts/primary_family.py`): the eight tests of preregistration
  Sec. 4 (three rejections). The four-test MUSIC-AVQA restriction of the 2026-08-16 amendment and a
  positive-control restriction are post hoc sensitivity analyses.

Checks added after a second simulated review (preregistration entries of 2026-11-28, written
before the cells ran; `scripts/run_round2_cells*.sh`, `eval_results/r2*_*.json`):

- **Determinism.** One cell per system run twice: 0 of 300 outputs differ for all three.
- **Length-matched null for VideoLLaMA2.1-AV** (`--null_length matched`). The whole-track delivery
  cells had a 30 s silent null; with silence as long as each track the gains and the interaction
  are unchanged.
- **Blank stimulus.** The adapters blank video differently (black frames vs a zeroed normalised
  tensor). Each Whisper-family system re-run under the other's definition: the delivery difference
  between them stays positive under both (`BLANK_STAGE`).
- **Clean-video shuffled cells**, so every reading code is computed against both nulls. Two music
  cells change code (n under silence, t under shuffled audio) and are reported as null-dependent.

**Held-out confirmation** (preregistration, 2026-11-28; pushed in `7edf1b5` before any held-out cell
ran). Eight one-sided endpoints with Holm on 300 new items per domain
(`scripts/prepare_heldout_confirm.py`, `scripts/run_heldout_confirm.sh`,
`scripts/confirm_heldout.py`; outputs `eval_results/ho_*.json`, `eval_results/heldout_confirm.json`).
**All eight endpoints were rejected under Holm** (e.g. the paired Whisper-family delivery
difference on new music items: +12.33 pp, 95 % CI [+6.33, +18.30]). Of the six descriptive
reading codes, four reproduced; the two music cells that deliver did not keep their pilot codes
(Qwen2.5-Omni: no detectable audio-unique signal on music under either null; VideoLLaMA2.1-AV: the reverse
null-dependence). Cells that ran out of GPU memory on shared hardware were re-run with the
frozen adapters (`scripts/heldout_supervisor.py`); the failed outputs are kept in
`eval_results/ho_failed/`, except four that a numbering error overwrote, and the run logs are
in `eval_results/ho_logs/`. The three items of one long AVUT video are scored wrong for
Qwen2.5-Omni (context) and for VideoLLaMA2.1-AV given the whole track (memory). That handling
and its sensitivity analysis (`scripts/confirm_heldout_sensitivity.py`) are in the
preregistration's 2026-11-29 notes: the author's dated record, written before the analysis ran
and pushed with its results.

The manuscript itself is not included here while it is under review.

## What is deliberately **not** here

**No video or audio media, from any dataset.** All three corpora used or referenced are
YouTube-sourced and redistributing their media is not ours to authorise:

- **MUSIC-AVQA** (Li et al., CVPR 2022) — obtain from the authors' official release.
- **AVUT** (EMNLP 2025) — **licence unresolved**: the dataset card carries no licence field
  and the repository no LICENSE file, as of 2026-08-14. We use it for internal research
  evaluation only and redistribute nothing.
- **VGGSound-derived AVQA** — an anchor we used earlier and withdrew after finding it
  misattributed; it appears here only as an inertness control.

No model weights. All models are third-party checkpoints obtained from their own releases.

`splits/` contains item identifiers and question ids, so the exact evaluation subsets are
reconstructible once you have obtained the media yourself.

## Reproducing

```bash
pip install -e ".[dev,analysis]"
# or, exactly: pip install -r requirements-frozen.txt --extra-index-url https://download.pytorch.org/whl/cu128
pytest tests/                                   # regression suite
python scripts/make_crossover_figures.py        # figures + every quoted number
python scripts/primary_family.py                # the registered 8-test Holm family (+ two restrictions)
python scripts/confirm_heldout.py               # the held-out confirmation
python scripts/confirm_heldout_sensitivity.py   # its registered sensitivity analysis
python scripts/delivery_gain.py                 # delivery gate G_A for every model
python scripts/pooled_sg.py --model cmss_music_vsalm2
```

These need no media, checkpoints or path variables. Running a model adapter does: see
`PATHS.md` for the variables, `MODELS.md` for checkpoint and upstream-code revisions, and
`envs/` for each adapter's environment (pip lists captured on 2026-11-09, after the grid ran;
the lists for the 2026-11-28 sensitivity and held-out runs are in `eval_results/r2_env/`; CUDA
wheels need the PyTorch index, e.g. `cu124` for `envs/qwenomni.txt`).

The grid runners require the media and the model checkpoints, and are provided so the
procedure is inspectable rather than because they can be run from this repository alone.

## Status of the claims

The protocol, the estimands and the 20 pp delivery gate were preregistered before the runs.
The crossover, the item-level split, the envelope, and the probes are **exploratory** —
formulated after the confirmatory grid, prompted by internal and simulated review — except
for the eight endpoints of the held-out confirmation, which were fixed and pushed before any
held-out cell ran. Our preregistered primary claim was **not met**, and the paper says so.
The third front end was added by a dated amendment (2026-09-14) written before any result
from the corrected adapter was observed; that entry first appears in the public history in
the same commit as its results (`526386b`, 2026-10-05), so it is the author's dated record,
not an externally timestamped one. `preregistration.md` records each outcome with its date;
its retrospective entries say so.

## Citation

Citation details will be added if the paper is accepted.
