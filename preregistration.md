# Preregistration v0 — Causal Modality Substitution Surface (CMSS)

> **Status: FROZEN-ON-COMMIT.** This document fixes estimands, thresholds, the
> primary test family, and kill criteria **before any pilot data is seen**, per
> TOP_PLAN.md §2.3 / §7.1 (W1) and the immediate-action list. Numbers here are
> *decision rules*, not results. Any change after the first pilot run must be
> recorded in a dated amendment block at the bottom, never by editing the frozen
> body — the whole point of preregistration is that thresholds cannot be moved to
> fit observed data.
>
> Authored: 2026-07-12 (Asia/Seoul). Aligns with `TOP_PLAN.md` (2026-07-11).
> Confirmatory scope = C1, C2, C4. Exploratory scope = C3, C5 (labelled as such in
> the paper; no causal language).

---

## 1. Research question & core claim (locked wording)

**Does measuring the substitution response — how an AV-LLM reallocates to one
modality as the *other* modality's reliability degrades continuously — distinguish
genuine progressive fusion from last-moment fallback, in a way that fixed clean-input
accuracy cannot?**

Core claim under test (C1): clean-input accuracy hides conditional modality reliance;
CMSS identifies late-fallback or non-continuous substitution regimes across multiple
AV-LLMs. This is a **behavioral causal-effect** claim about randomized input
interventions, **not** a claim about internal representational mechanisms. Language
like "the model thinks/decides" is prohibited.

---

## 2. Estimands (fixed definitions)

For item `i`, audio state `a`, visual reliability level `v`, let `Y_i(a, v) ∈ {0,1}`
be answer correctness.

- **Conditional audio contribution** at visual level `v`:
  `Δ_A(v) = E_i[ Y_i(real_audio, v) − Y_i(null_audio, v) ]`
  where `null_audio` is the **primary** audio-removal operator = `silent` (zeros).
  `shuffled` is a **secondary** audio-removal operator reported alongside; `silent`
  is primary because it is deterministic and does not inject cross-item content.
- **Substitution gain**: `SG = Δ_A(v_low) − Δ_A(v_clean)`, with `v_low` = the most
  degraded **non-blank** visual level (`severe`, severity 1.0). The fully-blank video
  endpoint is **not** used to compute SG (it is the delivery positive control, §4).
- **Switch threshold**: `τ_switch` = the smallest degradation level at which
  `Δ_A(v)` exceeds `Δ_A(v_clean)` by ≥ **10 pp** (primary margin). Sensitivity also
  reported at **5 pp** and **15 pp**. The 10 pp margin is fixed here, pre-pilot.
- **Fusion area**: area where full-modal log-odds exceed the better unimodal
  (audio-only, video-only) baseline, computed on item-level log-odds and on the hard
  subset to avoid ceiling artifacts.

---

## 3. Intervention grid (fixed)

### 3.1 Visual reliability axis
Implemented by `src/videollm/data/video_degradation.py` (deterministic, seed-fixed).

- **Severity levels (ordinal):** `clean = 0.0`, `mild = 0.33`, `medium = 0.66`,
  `severe = 1.0`. Plus `blank` = full frame removal, handled as the **positive
  control**, not as a degradation severity.
- **Corruption families (all four, pre-registered as equal):** `motion_blur`,
  `occlusion`, `frame_drop`, `downscale`. Primary curve = **per-family**, then
  aggregated only after per-family direction agreement is checked (C4).
- **Natural-corruption subset:** ≥1 subset of naturally low-visual-SNR items, held
  out to confirm the synthetic-artifact conclusion is not an artifact (C4).

### 3.2 Audio axis
`real` (baseline), `silent` (primary null), `shuffled` (secondary null), plus
`noise`, `shifted` retained for continuity with the existing 5-mode protocol.

### 3.3 Positive control (delivery validation)
Blank-video-with-audio and blank-audio-with-video per model per domain. A model that
does **not** pass both delivery controls is excluded from the headline and marked
`unvalidated` (never silently dropped).

---

## 4. Primary confirmatory test family (fixed; Holm-Bonferroni)

The **primary family** for family-wise correction is exactly:

1. `SG > 0` test per (model × domain), audio null = `silent`, family = pooled visual
   (after per-family agreement gate). → the C1 tests.
2. Delivery positive-control `real vs blank-video-silent` per (model × domain). → C2/
   delivery.
3. `τ_switch` existence per (model × domain).

Everything else (per-family SG, per-severity Δ_A, shuffled variants, noise/shifted,
Shapley/PID attributions, low-level-competence regressions, mitigation) is
**secondary/exploratory** and reported without inclusion in the primary Holm family.

Multiplicity: Holm-Bonferroni at **α = 0.05** over the primary family. The existing
`scripts/multiple_comparison_correction.py` (Holm + BH) is the reference
implementation and will be extended to the CMSS family.

---

## 5. Success thresholds (pinned, from TOP_PLAN §2.2)

| Claim | Pass criterion (pre-fixed) |
|---|---|
| **C1** (main) | `SG ≥ 10 pp` (Holm-corrected `p<0.05`) in **≥3/4** model families and **≥2/3** domains; Spearman between clean-accuracy rank and SG rank `|ρ| < 0.5`; changepoint (cliff) model beats linear by **ΔAIC ≥ 10** or significant held-out-likelihood gain. |
| **C2** (support) | ≥2 model pairs with similar endpoint R−S but `τ_switch`/curve-AUC differing, bootstrap 95% CI excluding 0. |
| **C3** (exploratory) | leave-one-model-out `R² ≥ 0.40` or Spearman `ρ ≥ 0.6`, 95% bootstrap CI excludes 0. Else demoted to exploratory correlation. |
| **C4** (support) | SG direction agrees in **≥3/4** corruption families; **≥90%** of 200 human-audited pairs preserve answer semantics; natural-subset effect direction agrees. |
| **C5** (exploratory) | corrupted-region accuracy **+≥5 pp**, fusion area **+≥15%** relative, clean-accuracy drop **≤1 pp**, both model families paired `p<0.05`. |

**Single point of failure:** C1 cross-domain replication (§2.3). If SG is large only
on MUSIC-AVQA, or the curve is flat once the blank endpoint is excluded, the top-tier
main claim collapses and the work descends to Plan B (evaluation/benchmark paper).

---

## 6. Statistical protocol (fixed, from TOP_PLAN §3.5)

- **Resampling unit = video cluster** (not QA row), bootstrap **10,000** resamples,
  **seed = 2027**, to handle within-video question correlation.
- Item-paired interventions: **exact McNemar** or **paired permutation**.
- **Equivalence** ("no difference") uses **TOST**, margin **±3 pp** accuracy;
  curve-AUC margin fixed from pilot-independent practical bound. Non-significance is
  never reported as equivalence.
- **Seeds:** stochastic corruption ≥ **3** seeds; headline severities/models **5**
  seeds; deterministic zero/shift use item bootstrap instead of seed repeats.
  Mitigation training: **3** independent seeds, full ±95% CI + per-seed disclosure.
- **Curve-shape comparison:** linear vs monotone spline vs changepoint, compared by
  held-out video likelihood / AIC. Cliffs are never declared by eye.
- **Data hygiene:** pilot/threshold-selection set and final test set are
  **video-disjoint**.

---

## 7. Kill / pivot gates (fixed, from TOP_PLAN §4.2)

| Gate | Kill/pivot condition | Action |
|---|---|---|
| W2 harness | model fails A/V positive control OR deterministic replay < 99.5% | kill that adapter/model (≤2 days diagnosis) |
| W3 MUSIC pilot | both validated externals `SG < 5 pp` in graded region AND curve adds nothing over binary endpoint | pivot universal-late-fallback claim → ICASSP diagnostic extension |
| W6 cross-domain | 2nd domain effect direction opposite OR 95% CI within ±5 pp equivalence | kill "general law"; reassess as domain-taxonomy paper |
| W9 artifact validity | human semantic preservation < 90% OR ≥2 corruption families disagree in direction | kill causal-reliability wording → "intervention sensitivity" |
| W12 breadth | validated model families < 4 OR domains < 3 | pivot ICML target → NeurIPS 2027 or ICASSP/ACM MM |
| W16 predictor | regime predictor `R² < 0.2` and no architecture-taxonomy explanation | kill C3 from main paper |
| W19 mitigation | both models corrupted-gain < 3 pp OR clean-drop > 2 pp | kill C5 → negative-result appendix |

---

## 8. Models & domains (headline scope)

- **Models (headline requires passing both delivery controls per domain):**
  VideoLLaMA2.1-7B-AV, video-SALMONN 2+, one of {Ola-7B, VITA} [checkpoint TBD],
  Qwen2.5-Omni-7B (headline only after its audio positive control is fixed &
  re-validated). AGTA/No-Bridge/Vision-Only = calibration only, separated from the
  main model table, no general-performance claims.
- **Domains (≥3 for C1):** MUSIC-AVQA (+Hard) [anchor], AVUT [audio-centric], one of
  {AV-Odyssey/DeafTest, AV-speech LRS3-based QA} [3rd domain].

---

## 9. What is explicitly NOT claimed pre-result

- No headline number, no "models exhibit late fallback", no title/abstract claim is
  asserted until the preregistered tests run on the **final test split**.
- AGTA is not a contribution; it is a calibration probe.
- Synthetic corruption alone does not establish "causal reliability" — this needs the
  human-audit + natural-subset gate (C4) to survive.

---

## Amendments (append-only; dated)

### 2026-08-12 — interpretation rule for `SG` under a `Delta_A` ceiling
**No threshold is changed.** `SG >= 10 pp` (C1), the primary Holm family, the TOST
margin, and every kill criterion stand exactly as frozen above.

**Observation prompting this note (pilot, clean cells only):** the two models sit at
opposite ends of the protocol's range at `v = 0` — AGTA `Delta_A(clean) = +42.7 pp`
(real 75.7% vs silent 33.0%) and video-SALMONN 2+ `Delta_A(clean) = -1.3 pp`
(real 93.7% vs silent 95.0%).

**Problem.** `SG = Delta_A(v_severe) - Delta_A(v_clean)` measures the *increase* in audio
reliance. A model already near-maximally reliant at clean input has almost no headroom:
AGTA cannot gain much beyond +42.7 pp because silent accuracy is already near chance.
Its `SG` may therefore be small or negative for a reason that has nothing to do with
substitution. §5 anticipated a ceiling on *accuracy* (hard subset, log-odds); it did not
anticipate a ceiling on `Delta_A` itself.

**Rule (fixed now, before the degraded cells are read):**
1. `SG` is always reported **alongside `Delta_A(clean)`**; it is never interpreted alone.
2. A model with `Delta_A(clean) >= 25 pp` is flagged **headroom-limited**, and a failure
   to reach the `SG` threshold is reported as *uninformative for that model*, not as
   evidence against substitution.
3. The C1 pass criterion (>=3/4 model families, >=2/3 domains) is evaluated over
   **non-headroom-limited** models; headroom-limited models are reported separately and
   never used to argue either for or against C1.
4. This rule is symmetric and was fixed without seeing any degraded-cell result, so it
   cannot be tuned to favour an outcome.

The 25 pp flag threshold is set now and will not be revisited after the degraded cells
are seen.

### 2026-08-12 — damage-normalised `Delta_A` registered as EXPLORATORY
**Confirmatory analysis is unchanged.** `SG` and `tau_switch` remain defined on the raw
severity axis exactly as frozen in §2–§3. Nothing below is used to evaluate C1–C5.

**Observation (pilot, video-SALMONN 2+, two families).** Raw `SG` differs 2.6× between
corruption families — motion blur `+19.3 pp`, occlusion `+7.3 pp` — but the families
destroy very different amounts of visual information at the same nominal severity. Using
**silent accuracy as the vision-only reference**, the drop from its clean value measures
how much visual evidence a corruption actually removed:

| family | `SG` | vision-only loss at sev 1.0 | `SG` per pp of loss |
|---|---|---|---|
| motion_blur | +19.3 pp | 30.3 pp | 0.637 |
| occlusion | +7.3 pp | 13.0 pp | 0.564 |

Normalised this way the two families nearly coincide, and the per-severity ratios fall in
0.33–0.68. This suggests `Delta_A` tracks *how much vision was destroyed* rather than
*which corruption destroyed it* — relevant to C4, since a pure synthetic-artifact story
would predict the two structurally different corruptions to diverge.

It also exposes a confound in the confirmatory metric: occlusion's `tau_switch` is `none`
only because occlusion at severity 1.0 removes less visual evidence (13 pp) than motion
blur does at 0.66 (20 pp). Severity labels are **not equivalent across families**, so
`tau_switch` is not comparable between them on the raw axis.

**Status: exploratory.** This lens was constructed *after* seeing pilot results, so it is
reported separately, never substituted for the preregistered axis, and cannot be used to
rescue a claim that fails on the frozen definitions. If it is to become confirmatory, it
must be re-registered with thresholds fixed before the final test split is touched.

### 2026-08-13 — C1 OUTCOME RECORDED, and a new primary claim registered

**Part 1 — C1 result on the frozen criteria: NOT MET.**
Recorded before any replacement claim, so the swap cannot be read as moving goalposts.

Pilot, video-SALMONN 2+ (n=300, MUSIC-AVQA, the one delivery-validated external model):

| quantity (frozen definition) | value | criterion | outcome |
|---|---|---|---|
| pooled `SG` (§4 primary basis) | **+9.08 pp** [+6.75, +11.58] | ≥ 10 pp | **not met** (CI straddles it) |
| per-family `SG` | +19.3 / +7.3 / +2.3 / +7.3 | — | 3 of 4 below 10 pp |
| `tau_switch` | defined for motion_blur only | — | 1 of 4 families |
| model families | 1 | ≥ 3/4 | not met |
| domains | 1 | ≥ 2/3 | not met |

`SG` is positive with CI excluding zero in **4/4** families, so the W3 kill criterion
(`SG < 5 pp`) is *not* triggered — the effect is real but smaller and more
family-dependent than C1 required.

**Also refuted: the late-fallback hypothesis.** The `Delta_A` curve is smooth, and the
`SG`/vision-loss ratio is near-constant (0.665 ± 0.084) rather than rising with damage.
A genuine late fallback predicts a rising ratio. Note the ratio is
`1 − D_R/D_S` by construction (see the 2026-08-12 amendment), so it is a *description* of
the curve, not independent evidence about it.

**AGTA is withdrawn from all visual-axis analysis.** Its blank-video control equals its
clean condition (75.67% vs 75.67%, −1.00 pp on the silent arm), so the visual
intervention cannot be shown to reach the model. Per §3.3 it is `unvalidated` on the
visual axis. This supersedes the "headroom-limited" framing of the 2026-08-12
amendment, which described the symptom and misattributed the cause.

**Part 2 — new primary claim (M1), registered as EXPLORATORY pending confirmation.**

> **Clean-input modality ablation is not a valid test of modality grounding.** A model
> can measure as audio-independent at clean input while demonstrably exploiting audio
> once the other modality degrades.

Motivating observation (pilot; this claim was formed *after* seeing it, hence
exploratory): video-SALMONN 2+ has `Delta_A(clean) = −1.33 pp` (exact McNemar p = 0.45)
yet under severe motion blur exceeds its *better single channel* by **+17.33 pp**
(82.67% vs max(audio-only 65.33%, vision-only 64.67%)). The same model reads as
"ignores audio" and "fuses competently" depending only on where it is measured.

**Confirmatory design, fixed now, before the final test split is touched:**

1. **Eligibility.** A model enters only if it passes *both* delivery controls: audio
   (`blank-video real` − `blank-video silent` ≥ 20 pp) and visual
   (`clean silent` − `blank-video silent` ≥ 20 pp).
2. **Apparent independence.** `Delta_A(clean)` is TOST-equivalent to zero at ±3 pp,
   *or* its exact-McNemar p > 0.05.
3. **Utilisation gap.** `max_v [ both(v) − max(audio_only, vision_only(v)) ] ≥ 10 pp`,
   with a video-cluster bootstrap CI excluding zero.
4. **M1 is met** if ≥ 2 eligible models satisfy (2) and (3) simultaneously, in ≥ 2
   domains.
5. Holm–Bonferroni over the M1 family (one gap test per model × domain), α = 0.05.

Thresholds (20 pp delivery, ±3 pp equivalence, 10 pp gap, ≥2 models, ≥2 domains) are
fixed as of this entry and will not be revisited after the test split is run.

**Dropped:** C3 (predictor) — leave-one-model-out `R² ≥ 0.40` over ~4 models is not
estimable. C5 (mitigation) — deferred; M1 does not depend on it.

### 2026-08-14 — M1 OUTCOME: NOT MET (1 of 2 required models), and why

Second delivery-validated external model completed (VideoLLaMA2.1-AV, n=300,
MUSIC-AVQA, 28/28 cells). Both delivery controls pass (audio +67.3 pp, visual
+68.0 pp), so the model is eligible.

| M1 condition | video-SALMONN 2+ | VideoLLaMA2.1-AV |
|---|---|---|
| (1) eligibility — both delivery controls | PASS | PASS |
| (2) apparent independence at clean | PASS (`Delta_A` −1.33 pp, p = 0.45) | **FAIL** (+3.00 pp, p = 0.023) |
| (3) utilisation gap ≥ 10 pp, CI > 0 | PASS (+17.33 pp [+12.0, +22.7]) | **FAIL** (max +4.33 pp) |

**M1 is NOT met**: it requires ≥ 2 models satisfying (2) and (3) simultaneously in
≥ 2 domains; the evidence stands at 1 model, 1 domain. Thresholds are not being
relaxed to admit the second model.

**The reason is a property of the benchmark, and it is measurable.** Single-channel
accuracies on the same 300 items (chance 25%):

| model | audio only (video blanked) | vision only (audio silent) | both |
|---|---|---|---|
| video-SALMONN 2+ | 65.33% | 95.00% | 93.67% |
| VideoLLaMA2.1-AV | **93.67%** | 94.33% | 97.33% |

For VideoLLaMA2.1-AV **either channel alone nearly solves MUSIC-AVQA**, so "both"
cannot exceed "best single" by much — condition (3) is bounded above at ~+4 pp by the
benchmark, not by the model. For video-SALMONN 2+ audio alone reaches only 65%, which
is what leaves room for the +17 pp gap.

This supplies a mechanism for the near-zero `Delta_A(clean)` reported here and in prior
work: **the benchmark is massively modality-redundant**, so removing one channel costs
little regardless of whether the model can use it. It is a property of the testbed, not
evidence that models ignore audio.

**Consequence for scope.** M1 as registered cannot be settled on MUSIC-AVQA alone: a
benchmark where each channel is independently near-sufficient has no headroom for the
utilisation gap. Any confirmatory test of M1 requires a domain where single-channel
accuracy is well below joint accuracy. Domain 2 (AVUT — audio-centric,
text-shortcut-filtered) is therefore not optional breadth; it is the precondition for
the claim to be testable at all.

### 2026-08-16 — AVUT domain: VideoLLaMA2.1-AV fails delivery validation (`unvalidated`)

Recorded as an **outcome**, not a change to any registered criterion. Thresholds and the
delivery-gain definitions are exactly those already applied to MUSIC-AVQA.

VideoLLaMA2.1-AV on the AVUT pilot (300 items / 117 videos):

| control | MUSIC-AVQA | AVUT | criterion |
|---|---|---|---|
| audio delivery gain | +67.33 pp | **+0.33 pp** | ≥ +20 pp → **FAIL** |
| visual delivery gain | +68.00 pp | **+15.00 pp** | ≥ +20 pp → **FAIL** |

Per §3.3 the model is **`unvalidated` on AVUT**: its Δ_A(v) ≈ 0 at every visual severity
and `SG` = −1.0 pp [−5.6, +3.5] are **not reported as a null result about the model**,
because a non-delivering channel produces exactly that surface. The AVUT grid is still
completed and archived so the record is not a partial one, but no AVUT cell for this
model enters any confirmatory family.

Three candidate mechanisms were tested and none explains the failure: clip length
(gain +1.4 / +0.0 / +0.0 pp for <30 s / 30–60 s / >60 s), task family requiring speech
(+2.2 pp speech vs −2.5 pp non-speech), and audio stream format (both corpora aac /
44.1 kHz / stereo). Answer parsing is clean (0 empty, 0 non-ABCD of 300). The same clips
yield video-SALMONN 2+ a Δ_A(clean) of +13.3 pp, so the audio is present and usable.

**Registered limitation of §3.3 arising from this.** The delivery control uses task
accuracy as its proxy for delivery, so it cannot distinguish *signal not delivered* from
*signal delivered but unusable for this task family*. It is therefore sufficient to
**withhold** a null (its purpose) but not to **diagnose** one. Future registrations should
pair each domain with a channel-specific probe task the model is independently known to
solve on the same clips. This limitation is to be stated in the paper, not omitted.

**Ordering change adopted for all future sweeps.** Delivery controls run *before* the
graded grid, not after it (`scripts/run_avut_poscontrols.sh`). On the original ordering
this failure would have surfaced only after the final cell, by which point an
uninterpretable null had the shape of a finding.

### 2026-08-16 — AVUT domain: video-SALMONN 2+ also fails delivery; M1 FINAL = NOT MET

Second outcome for the same domain, recorded under the criteria fixed at 2026-08-13 §1.
No threshold was relaxed.

| AVUT | audio delivery gain | 95% CI | vs. ≥ +20 pp |
|---|---|---|---|
| video-SALMONN 2+ | +14.00 pp | [+8.39, +19.68] (excludes 0) | **FAIL** |
| VideoLLaMA2.1-AV | +0.33 pp | [−4.07, +4.70] (includes 0) | **FAIL** |

Both models are `unvalidated` on AVUT, so **no AVUT cell enters any confirmatory family**
and M1 still rests on one model in one domain: **FINAL VERDICT NOT MET** (see
`M1_VERDICT.md`). The AVUT grid is completed and archived regardless, so the record is not
partial.

**The two failures are qualitatively different and the criterion cannot tell them apart.**
video-SALMONN's gain excludes zero — audio is delivered and carries task information, it
merely does not reach an absolute 20 pp (upper CI bound +19.68). VideoLLaMA2.1-AV's
includes zero — indistinguishable from no delivery at all.

**Second registered limitation of §3.3.** The 20 pp bar is an *absolute* threshold on a
quantity the benchmark bounds. It was calibrated on a domain with high single-channel
accuracy, and it is structurally in tension with the property M1 requires: a domain where
neither channel alone suffices must produce small single-channel gains. A domain therefore
cannot easily satisfy both "testable for M1" and "passes delivery validation".

*Recommended replacement, for the next registration only — not applied here:* replace the
absolute bar with (a) a test that the gain excludes zero, plus (b) a channel-specific
probe task the model is independently known to solve from that channel alone on the same
clips. This also fixes the first §3.3 limitation recorded above, since a probe measures
delivery directly rather than through task accuracy.

**Pooled-visual basis is now reproducible.** `scripts/pooled_sg.py` recomputes the
preregistered §4 statistic from the cell JSONs; it reproduces the recorded
`SG = +9.08 pp [+6.75, +11.58]` for video-SALMONN 2+ on MUSIC-AVQA exactly.

### 2026-08-19 — EXPLORATORY: audio access is not the cause of the AVUT null; the front end is

**Not preregistered.** This is a diagnostic follow-up prompted by an internal adversarial
review, run after the confirmatory grid was complete. It is reported as exploratory and
changes no registered criterion or outcome.

**What the review found.** Two undisclosed mechanisms, either individually sufficient to
explain VideoLLaMA2.1-AV's `+0.33 pp` audio delivery on AVUT, both missed by the
covariate checks recorded on 2026-08-16:

1. **Audio access is confounded with domain.** The real condition is assembled by upstream
   `process_audio_from_video` via `ConstantClipsPerVideoSampler(clip_duration=2,
   clips_per_video=8)`: eight 2-second windows spliced end to end and zero-padded to 30 s,
   i.e. 16 s with the time axis broken at every splice, at any clip length. Measured over
   the actual media: the anchor domain (median 10.0 s) gets **100.0%** coverage on 299/299
   clips; AVUT (median 56.2 s) gets **28.5% median, 12.2% worst**, with only 9/117 clips
   fully covered.
2. **Front-end capability mismatch.** VideoLLaMA2.1-AV is fronted by **BEATs**
   (`videollama2/model/encoder.py:10`), an AudioSet event-tagging encoder with no lexical
   readout; video-SALMONN 2+ is fronted by **Whisper**. AVUT is a speech-understanding
   benchmark: 182/300 pilot items are lexical (Character Matching 85, Information
   Extraction 50, OCR Matching 47) over meeting / interview / talkshow / debate / TED
   speech video.

**Controlled test.** `--audio_access contiguous` was added to the adapter (default
behaviour unchanged; the flag is recorded in every output payload). It feeds the real
condition the first 30 s unbroken, through the same fbank tail the null conditions use.
The silent condition is byte-identical on both paths and was reused as the baseline.

| VideoLLaMA2.1-AV, blank-video delivery control | gain | 95% CI |
|---|---|---|
| AVUT, `sampled` (8x2 s spliced, 28.5% coverage) | +0.33 pp | [−4.07, +4.70] |
| AVUT, `contiguous` (first 30 s, ~53% coverage) | **+1.67 pp** | [−2.70, +6.14] |
| anchor, `sampled` | +67.33 pp | — |
| anchor, `contiguous` | **+67.33 pp** | — |

**Outcome.** Roughly doubling audio coverage and restoring the time axis moves the AVUT
delivery gain by **+1.33 pp**, leaving it far below the 20 pp bar with a CI still covering
zero. On the anchor domain, where all clips are under 18 s and the two paths are
near-equivalent by construction, the change is **exactly 0.00 pp** — so the manipulation
did not damage the audio path and behaves as predicted where it should be inert.

**Audio access is therefore a real confound but not the cause.** The binding constraint is
the front end: an event-tagging encoder cannot perform lexical tasks, and no amount of
audio access repairs that. This supersedes the 2026-08-16 statement that no candidate
mechanism explained the null — that statement was wrong, and it was wrong because the
covariate list omitted the encoder architecture and the harness's audio sampler.

**Consequence for §3.3.** This is a concrete instance of the first registered limitation:
the delivery control, scored by task accuracy, cannot separate *not delivered* from
*delivered but unusable by this front end*. Here the separation required an intervention on
the harness, not a split of the existing data. A channel-specific probe would have
diagnosed it directly.

### 2026-09-06 — RETROSPECTIVE: the anchor benchmark was replaced; earlier "MUSIC-AVQA" entries refer to a different corpus

**This entry is written after the data it describes**, and is labelled retrospective for
that reason. It should not be read as a pre-data record. It exists because the amendment
log otherwise stops on 2026-08-19 while every cell in the current manuscript dates from
2026-08-21 to 2026-08-30, which would leave the paper's entire evidentiary basis
unrecorded.

**What happened.** An adversarial internal review established that the corpus this project
had called "MUSIC-AVQA" throughout — `data/instruct/avqa_pilot_300.jsonl` — was not
MUSIC-AVQA (Li et al., CVPR 2022). It was a VGGSound-derived audio-event set: five
templated question stems over VGGSound class labels with three distractors, in which
audio-sufficiency holds by construction. The misattribution originated in this project's
own documentation and was propagated without checking the raw annotations.

**Every amendment dated before 2026-08-21 that says "MUSIC-AVQA" refers to that
misattributed corpus, not to MUSIC-AVQA.** The most consequential instance is the
2026-08-14 entry reporting VideoLLaMA2.1-AV at "93.67 % audio only, video blanked". On the
real benchmark the same measurement is **42.33 %** against a 24.33 % floor. The
benchmark-redundancy claim built on that number is **withdrawn**; it was an artefact of the
misattributed set. This entry supersedes it rather than the earlier text being edited, so
the record of what was believed when stays intact.

**Replacement anchor, and its provenance.**

| field | value |
|---|---|
| dataset | MUSIC-AVQA (Li et al., CVPR 2022), official release |
| annotations | GeWu-Lab/MUSIC-AVQA `data/json_update/avqa-test.json`, 9{,}129 active records |
| annotations sha256 | `76ce24ee02fd85e28038605aedd4f62633e1335ccda96a1fcf7340b5feaf230e` |
| videos | official real-video archive only; the synthetic (`esa*`) subset was never downloaded |
| coverage | 7{,}365 of 9{,}129 test items have a real video (80.7 %) |
| pilot | 300 items / 206 videos, held out by whole video, seed 2027 |
| pilot sha256 | `76fbcaa9067ed1252e663d0fc741f4f56c47adc9ec411dc8299db3cbbcac6093` |
| scoring | closed 41-word vocabulary presented in each item's own prompt; normalised exact match |

**What was fixed before any outcome was seen, and what was not.** The split rule (hold out
whole videos, seed 2027, target 300 items) is the same rule used for the AVUT split and was
not tuned. The scoring decision (closed vocabulary, deterministic exact match rather than
the LLM-judge convention) was made before the grid, and validated on a 60-item set drawn
from **held-out** videos so that format decisions could not be tuned on the pilot: both
models parsed 60/60. The delivery controls were run **first** rather than last, per the
2026-08-16 ordering change.

**Not preregistered.** The crossover between audio front end and benchmark audio type, the
fusion-loss quantity, and the bound $\Delta_A(v) \le G_A$ are all exploratory. They were
formulated after the confirmatory grid, prompted by review. The manuscript labels them so.

**Outcome unchanged.** The preregistered primary claim (M1) remains **NOT MET**. No
threshold was altered at any point in this replacement.

### 2026-09-14 — Third front end reinstated: Qwen2.5-Omni-7B, and the configuration it will run under

**Status when this entry was written: no Qwen2.5-Omni outcome has been observed.** The
adapter has been repaired and its configuration fixed, but no delivery control and no grid
cell has been scored. This entry is written before the result so the configuration cannot
be read as having been chosen to produce one.

**Why it is being reinstated.** The manuscript records two front ends that could not be
reported (Sec. "Two Front Ends We Could Not Report"), and names two-front-ends-only as the
paper's largest open weakness. Qwen2.5-Omni was excluded for what was described as a
harness failure producing byte-identical generations. That description was correct but
incomplete, and the underlying defect is now identified and fixed.

**Defect 1: the audio never reached the model.** `scripts/eval_avqa_qwenomni.py` built its
conversation with a video block and a text block and no audio block, so the chat template
emitted no `<|AUDIO|>` placeholder. The waveform was computed into `input_features` and
never referenced by any token position. Measured on the rendered prompt: 42 input tokens
without the audio block, 144 with it. Verified identically under transformers 4.57.6 and
5.1.0. Confirmed by a before/after control on the same 8 items, same seed, same model, the
adapter being the only difference: pre-fix `real` and `silent` share one generation hash;
post-fix they do not.

Note that byte-identical output across audio conditions is *also* what a model that
perfectly ignores audio produces under greedy decoding. The two are separated by the
delivery control, not by the grid, and the delivery control agreed real-vs-silent on 47/47
items -- which is what identifies this as delivery failure inside our harness rather than a
property of the model. Had the distinction not been drawn, this paper would have reported a
fusion finding that was an artefact of its own code.

**Defect 2: superseded benchmark.** The stored `qwenomni_*.json` cells used the 98-item A--D
subset replaced on 2026-09-06. They are retained, not deleted, and marked in
`eval_results/QWENOMNI_STALE.md`. No number from them enters any table.

**Defect 3: silent context overflow, and the configuration change this registers.**
`qwen_omni_utils` budgets a video's pixels from `MODEL_SEQ_LEN`, which defaults to 128000.
This checkpoint's context is 32768. At the default, high-resolution MUSIC-AVQA clips render
to about 43.5k tokens. The overflow is silent: the tokenizer emits its length warning once
per process, and the adapter records no per-sample failure, so affected items would decode
past the end of the position embeddings and be scored as ordinary answers. Two of the first
six items measured were over the limit.

Registered configuration: **`MODEL_SEQ_LEN = 28000`**, set in the adapter before
`qwen_omni_utils` is imported, together with a hard guard that raises if an item's sequence
plus its 64 generated tokens would exceed 32768. The guard is deliberate: an item that
cannot be measured is recorded as a failure rather than silently mis-decoded.

*What this costs, stated plainly.* The cap reduces spatial resolution on clips that exceed
the budget, so for those items "clean" means clean at this model's token budget. It is
applied identically to every cell and every audio condition, so the paired estimand
$\Delta_A = $ real $-$ silent is differenced within an item at a fixed visual budget. On the
12 items measured, only the two over-budget clips changed (43{,}465 to 24{,}565 and 43{,}470
to 24{,}570); the other ten rendered unchanged. This is the same class of disclosure as the
model-level audio coverage asymmetry already reported for BEATs and Whisper, and it is
reported the same way: as a per-model configuration, not hidden in a footnote.

**What is not being changed.** The pilot, the split, the seed, the closed-vocabulary
scoring, the delivery-control ordering, and every threshold remain as registered. The
preregistered primary claim (M1) stands at **NOT MET**; a third front end can change the
scope of what the exploratory crossover claim covers, and it cannot retroactively satisfy
M1, which was resolved on 2026-08-16.

**Eligibility.** Qwen2.5-Omni enters the grid only if it passes the same delivery gate the
other models faced: $G_A$ = (blank video, real audio) $-$ (blank video, silent) significantly
positive on the 60 held-out items. If it fails, that is a result and not an exclusion --
a third instance of the delivery-versus-fusion distinction the paper is about -- and it
will be reported as one.

### 2026-11-10 — RETROSPECTIVE: corrections found in pre-submission review

**This entry is written after the data it describes** and changes no registered rule. It
records four facts that earlier entries or the manuscript had wrong or left unstated.

1. **Dates of the AVUT cells.** The 2026-09-06 entry says every cell in the manuscript dates
   from 2026-08-21 to 2026-08-30. That holds for the MUSIC-AVQA cells. The AVUT delivery and
   clean cells for VideoLLaMA2.1-AV and video-SALMONN 2+ date from 2026-08-14 to 2026-08-16;
   the anchor replacement did not affect them.
2. **Primary family.** The 2026-08-16 entries rule that no AVUT cell enters a confirmatory
   family. A manuscript draft nevertheless corrected over an eight-test family that kept the
   AVUT tests. The registered family is the four MUSIC-AVQA tests (Holm: two rejections,
   VideoLLaMA2.1-AV delivery and SG). The eight-test version is reported only as a labelled
   sensitivity analysis (`scripts/primary_family.py`, `eval_results/primary_family_holm.json`).
3. **Qwen2.5-Omni input.** The adapter registered on 2026-09-14 fed the first 30 s of each
   track, zero-padded, with 30 s of silence as the null. A manuscript draft said the model
   received the full track. Its four estimand conditions were rerun with the whole track and
   silence matched to each item's length (`*_qwenomni_fulltrack_*`). These are exploratory,
   and the as-run cells remain the reported grid.
4. **Held-out videos used.** The encoder probe (1,319 clips) and the two 60-item checks drew on
   MUSIC-AVQA videos held out from the pilot: 1,361 of the 4,920 in total. Those videos must not
   be used for a final confirmatory test. The other 3,559, and all 574 held-out AVUT videos,
   are untouched.

### 2026-11-28 — Sensitivity cells requested by the second simulated review (written before any of them ran)

**Status when this entry was written: none of the cells below has been run.** Every cell uses the
600 pilot items only; no held-out video is touched. All are exploratory sensitivity analyses: none
enters a confirmatory family, and the reported grid is unchanged. Adapter changes made for them
add an option whose default reproduces the as-run behaviour (`--null_length clip` for
VideoLLaMA2.1-AV, `BLANK_STAGE=frames` for Qwen2.5-Omni, `BLANK_STAGE=tensor` for
video-SALMONN 2+). Each new output records `adapter_sha256`; the as-run adapters are in the public
history at `5ac54e8`.

1. **Run-to-run determinism.** One as-run cell per system is repeated under a new filename:
   `r2rep_poscontrol_cmss_music_qwenomni_silent`, `r2rep_poscontrol_cmss_music_vsalm2_silent`,
   `r2rep_poscontrol_cmss_avut_vl2_silent`. Reported: the number of the 300 output strings that
   differ from the stored cell. If any differ, output-level differences between two runs of that
   system (for example Qwen2.5-Omni as-run against whole-track) are not attributed to the input
   alone.
2. **Length-matched null for VideoLLaMA2.1-AV.** The whole-track real cells
   (`full_poscontrol_cmss_*_vl2_real`) were paired with a 30 s silent null. New cells:
   `r2null_poscontrol_cmss_{music,avut}_vl2_silent` (blank video, `--null_length matched`), and
   for clean video `r2full_avqa_cmss_{music,avut}_vl2_real` (`--audio_access full`) with
   `r2null_avqa_cmss_{music,avut}_vl2_silent`. The access-matched interaction is reported under
   both nulls; the text cites the matched-null value. If its interval includes zero, the
   interaction is removed from the abstract.
3. **Blank stimulus.** Qwen2.5-Omni blanks decoded frames (black); video-SALMONN 2+ blanks the
   normalised tensor (mean colour). New MUSIC-AVQA cells, each system under the other's
   definition: `r2blank_poscontrol_cmss_music_qwenomni_{real,silent}` (`BLANK_STAGE=tensor`) and
   `r2blank_poscontrol_cmss_music_vsalm2_{real,silent}` (`BLANK_STAGE=frames`). The
   Qwen2.5-Omni minus video-SALMONN 2+ delivery difference is reported under both shared
   definitions. The claim that encoder family does not predict delivery is kept only if both
   intervals exclude zero.
4. **Clean-video shuffled cells** `r2shuf_avqa_cmss_{music,avut}_{vl2,vsalm2,qwenomni}`, so the
   item split and $C-C_0$ can be computed with a shuffled reference in both arms as well as
   with silence.

**Reading rule for the split table, fixed here.** A cell receives a single code (u, n or t) only
when the silent-referenced and shuffled-referenced versions agree. Where they disagree the cell
is reported with both codes and called null-dependent, and no conclusion rests on it. This rule
is written after the second review computed a shuffled floor on the existing blank-video cells
(VideoLLaMA2.1-AV / MUSIC-AVQA changes from n to t), so for those six cells it is post hoc; it is
fixed before the clean-video shuffled cells in item 4 exist.

### 2026-11-28 — CONFIRMATION on held-out videos: endpoints, rule and analysis fixed before any held-out cell ran

**Status when this entry was written: no model has been run on any item below.** This entry is
pushed to the public repository before the first held-out cell starts, so its commit is the
external timestamp the earlier entries lack.

**Items.** `scripts/prepare_heldout_confirm.py` continues the seed-2027 video order that built
each pilot and takes the next whole videos until 300 items, skipping every video already used:
the pilot's, and on MUSIC-AVQA also the 1,361 held-out videos used by the probe and the 60-video
set. MUSIC-AVQA: 300 items over 233 videos (`data/instruct/music_avqa_confirm_300.jsonl`,
sha256 `de7ea5dcb1fa1e2c198bc2c2ffff94d077a52d0e786c432e7f615ff315cf6e50`). AVUT: 300 items over 117 videos (`data/instruct/avut_confirm_300.jsonl`,
sha256 `3548625a239999585fc696c71dea56217771b29b9bf152f207646e38c363ded2`). AVUT videos are fetched from the benchmark's Hugging Face
repository, as the pilot's were.

**Cells.** Every system in its as-run configuration (the grid's defaults), per domain: blank
and clean video, each with real, silent and shuffled audio; for VideoLLaMA2.1-AV also the
whole-track real and length-matched silent blank cells (`scripts/run_heldout_confirm.sh`,
sha256 `df10f0fd69fbfa3d8fb633f933541987a153871b32fd7c5846b15c46879cf9a2`; outputs `ho_*`). Adapters at sha256 `374de0a2056f3e4f10fedad1c2a65b71f2766d9e041e074608131969326097f3` (Qwen2.5-Omni),
`128c743e0bd5956700c2460cb7b89be7b797a1406387e1a9a68a88024545037f` (video-SALMONN 2+), `87038c90a17db0bf43a844a00c1697edf3bebecb8781ab61a0aaf98670a327e6` (VideoLLaMA2.1-AV). Hashes are of the files as run here; the public copies of the runner and of the
video-SALMONN 2+ and VideoLLaMA2.1-AV adapters differ only by the path substitution in `PATHS.md`.

**Confirmatory family: eight one-sided tests, Holm-Bonferroni at alpha = 0.05**, video-cluster
bootstrap, B = 10,000, seed 2027, p = (1 + #draws <= 0) / (1 + B):
1. Qwen2.5-Omni minus video-SALMONN 2+ delivery gain on MUSIC-AVQA, item-paired, > 0.
2. The interaction (G_vS2+,AVUT - G_vS2+,MUSIC) - (G_VL2,AVUT - G_VL2,MUSIC), VideoLLaMA2.1-AV
   given the whole track with a length-matched silent null, > 0.
3-6. G_A > 0 in the four cells that delivered on the pilot: VideoLLaMA2.1-AV / MUSIC-AVQA,
   Qwen2.5-Omni / MUSIC-AVQA, video-SALMONN 2+ / AVUT, Qwen2.5-Omni / AVUT.
7-8. C - C0 > 0 (silent null) in the two pilot cells coded t: video-SALMONN 2+ / AVUT and
   Qwen2.5-Omni / AVUT.

**Descriptive only, no test:** the u/n/t code of all six cells under silence and under shuffled
audio by the rule fixed in the previous entry, and how many agree with the pilot's codes;
answer-change rates under blank video; the registered TOST (±3 pp, 90 % interval) for the two
cells whose pilot G_A included zero.

**Analysis.** `scripts/confirm_heldout.py` (sha256 `affa15328c822b654aceb80a83f97eba0454ab497efda1411171c15a6769b0b3`), validated before this
entry on copies of the pilot cells, where it reproduces the pilot's values. It imports its
estimators from `scripts/make_crossover_figures.py` and `src/videollm/cmss.py`; the source of
the functions it imports hashes to `a8dfa726fccfe12edb4045e5bd335cf7468821cc0fc71a39efe9780187e4d69b` and will not change.

**Reporting.** All eight tests and the descriptive readings are reported whatever their
outcome. A pilot finding that fails here is reported as not confirmed; nothing is re-run on
these items to change a result.

### 2026-11-28 (later, before the analysis ran) — two execution notes on the confirmation

**Written before `scripts/confirm_heldout.py` was run on any held-out cell; it changes no test,
item, cell or threshold.**

1. **Macro names.** Two LaTeX macro names written by `confirm_heldout.py` collided (`\HoEx…` was
   used both for endpoints 7-8 and for the per-cell descriptive values). The per-cell ones are
   renamed `\HoCellEx…`. That two-line change is the only edit; the file's sha256 is now
   `4745e2dc85d1270841e5a17fa1f185f1e738e089db0bcd2ef21b3ccf410c516a`, and the estimator
   functions it imports are unchanged (`a8dfa726…` as recorded above).
2. **Out-of-memory failures on shared GPUs.** Two cells failed to load their model and wrote no
   output, and in four VideoLLaMA2.1-AV cells the adapter caught out-of-memory errors on single
   items and stored empty answers. These are machine failures, not results: each such cell is
   re-run with the frozen adapter, arguments and items by `scripts/heldout_supervisor.py`, and
   the failed outputs are kept in `eval_results/ho_failed/`. The determinism check of the
   sensitivity cells (identical output on a repeated input for all three systems) is what makes
   a re-run reproduce every item that did not fail. Three AVUT items of one long video exceed
   Qwen2.5-Omni's context under every condition in its frozen configuration; the adapter scores
   them wrong in all conditions, and they are not re-run.

### 2026-11-28 — RETROSPECTIVE: corrections from the second simulated review

**Written after the data it describes; it changes no registered rule.**

1. **Primary family.** Entry 2 of the 2026-11-10 retrospective named the four MUSIC-AVQA tests
   as the registered family. That was wrong. Section 4 registers the SG > 0 test, the delivery
   control and tau_switch existence per model x domain for the two original systems over both
   domains: eight tests (tau_switch has no statistic), of which Holm rejects three. Excluding
   AVUT (the 2026-08-16 amendment) and keeping the positive-control cells are restrictions
   decided after results and are reported only as sensitivity analyses
   (`scripts/primary_family.py`).
2. **Equivalence.** The manuscript had said no equivalence margin was fixed for the speech
   contrasts. Section 6 fixes TOST at ±3 pp for every "no difference" claim. Applied, it is met
   in none of the 13 speech contrasts nor in either null-delivery cell; the manuscript now says
   so.
3. **Section 3.3 exclusion.** Section 3.3 excludes models failing the positive control from the
   headline. The two failing cells are what the paper interprets, so they are reported, labelled
   as failing, in the headline contrasts; the manuscript states the departure.
4. **The 2026-09-14 amendment** first appears in the public history in the commit that added its
   results (`526386b`, 2026-10-05). Its "written before any result" is therefore the author's
   dated record, as for the entries before September 2026.
5. **C1.** The original primary claim C1 (SG >= 10 pp with Holm in >= 3/4 model families and
   >= 2/3 domains) is not met: one cell qualifies. The manuscript's table of rules now lists it.

### 2026-11-29 — third execution note on the confirmation (before the analysis ran)

**Written before `scripts/confirm_heldout.py` was run on any held-out cell; it changes no test,
item, cell or threshold.**

1. **One video exceeds the free device memory for VideoLLaMA2.1-AV given the whole track.** In
   the two AVUT cells that give VideoLLaMA2.1-AV the whole audio track
   (`ho_full_poscontrol_cmss_avut_vl2_real`, `ho_null_poscontrol_cmss_avut_vl2_silent`), the
   three items of video `QEaL2sMxVfg` failed in every run that produced output (8 and 9 runs) with an
   out-of-memory error: the full-length audio needs a further 18.21 GiB on top of the 23-53 GiB
   already allocated, and no GPU shared with other jobs had that free. This is a device-memory
   limit under sharing, not the context limit of the Qwen2.5-Omni exception: on an otherwise
   empty 80 GB device it would probably fit. Those items stay empty and are scored wrong, as the
   adapter does. Clip-length cells of the same system answered them.
2. **Handling in endpoint 2.** Primary, as registered: all 300 items, the three empty items
   scored wrong in both VideoLLaMA2.1-AV whole-track cells (their paired delivery term is
   therefore zero). Sensitivity, reported beside it: endpoint 2 with the cluster `QEaL2sMxVfg`
   dropped from both systems on AVUT. If the two disagree on the Holm decision, both are stated.
3. **Which run is used.** The cell outputs are the earliest runs in which only those three items
   failed (whole track: attempt 1; matched null: attempt 5); the other kept runs agree with them
   on every item both answered (whole track 3 runs, matched null 8 runs, one exception below). One run under heavy
   memory pressure (matched null, attempt 3, 255 of 300 items failed) gave a different answer on
   3 of the 45 items it answered; it is kept with the other failed runs and not used. Every run
   is kept in `eval_results/ho_failed/` except the four lost ones below.
4. **Lost records.** A numbering error in `scripts/heldout_supervisor.py` (attempt number from
   the count of earlier files) overwrote four failed whole-track outputs with later ones under
   the same name; the items each failed run lost remain in the run log. The numbering now takes
   the highest earlier number plus one.

### 2026-11-29 (after the analysis ran) — corrections to the third execution note

**Written after `scripts/confirm_heldout.py` and `scripts/confirm_heldout_sensitivity.py` ran;
it changes no test, item, cell, handling or result.** An independent check of the run logs
found three statements in the note above inaccurate:

1. **The cause was not GPU sharing.** Of the 15 whole-track runs with a per-item log, 12 failed
   on a single 18.21 GiB allocation and 3 on a 6.07 GiB one, and one run started on an otherwise
   idle 80 GB device also failed: at the failure the process itself held 72 GiB, 18 GiB of it
   reserved but unallocated. The frozen adapter runs without expandable memory segments. "Needs
   a further 18.21 GiB on top of the 23-53 GiB" and "on an otherwise empty 80 GB device it would
   probably fit" are therefore wrong; the items failed under the frozen configuration.
2. **Runs.** Three runs, not two, failed to load the model and wrote no output (one of them a
   whole-track run under the supervisor); the counts of runs with output (8 and 9) stand.
3. **Lost records.** The items each overwritten run lost cannot be fully recovered from the run
   logs, in which concurrent runs interleave; only their failure warnings survive. The logs
   are released as `eval_results/ho_logs/`.

The note above and this one are the author's dated record; neither was pushed before the
analysis ran.

### 2026-11-29 (later) — a further correction to the note above

Item 1 above attributes the 72 GiB failure to the run started on the idle device, and counts
12 and 3 runs by allocation size. The run log interleaves the two concurrent whole-track cells,
so neither the attribution nor the per-run counts are supported. What the log does support:
every logged failure on these items is a single 6.07 or 18.21 GiB allocation; one run started
with the whole 80 GB device free and still failed; and at one logged failure the process held
72 GiB (18 GiB reserved but unallocated) while other processes held 0.4 GiB.
