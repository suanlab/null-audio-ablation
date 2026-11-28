"""Confirmatory analysis on the held-out splits (preregistration, 2026-11-28 confirmation entry).

Written and hashed before any held-out cell ran. It reads only ``ho_*`` cells, computes the
eight registered endpoints with one-sided video-cluster bootstrap p-values, applies
Holm-Bonferroni at alpha = 0.05 over the eight, and reports the descriptive readings. Every
endpoint is reported whatever its outcome.

Endpoints (one-sided, H1: > 0):
  E1  FamilyDiff   G_A(Qwen2.5-Omni) - G_A(video-SALMONN 2+), MUSIC-AVQA, item-paired
  E2  Interaction  (G_vS2+,AVUT - G_vS2+,MUSIC) - (G_VL2,AVUT - G_VL2,MUSIC), VideoLLaMA2.1-AV
                   given the whole track with a length-matched silent null
  E3  G_A > 0      VideoLLaMA2.1-AV / MUSIC-AVQA, Qwen2.5-Omni / MUSIC-AVQA,
  E4               video-SALMONN 2+ / AVUT, Qwen2.5-Omni / AVUT  (the four pilot cells that delivered)
  E5  C - C0 > 0   video-SALMONN 2+ / AVUT, Qwen2.5-Omni / AVUT  (silent null; the two pilot t cells)
Descriptive only: the u/n/t code of every cell under silence and under shuffled audio, its
agreement with the pilot code, answer-change rates under blank video, and the registered TOST
(+-3 pp, 90 % interval) for the two cells whose pilot G_A included zero.

Usage::

    python scripts/confirm_heldout.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from make_crossover_figures import (  # noqa: E402
    EVAL_DIR,
    MODEL_CELLS,
    N_BOOT,
    OUT_DIR,
    SEED,
    _draws,
    _fmt_p,
    _paired_vector,
    _preds,
    _reading,
    _split_counts,
    cluster_bootstrap_mean,
    correctness,
)

ALPHA = 0.05


def p_one(values: np.ndarray, cid: np.ndarray) -> float:
    """One-sided bootstrap p for mean > 0: (1 + #draws <= 0) / (1 + B)."""
    return (1 + int((_draws(values, cid) <= 0).sum())) / (1 + N_BOOT)


def cell(prefix: str, domain: str, model: str, suffix: str) -> Path:
    """Path of one held-out cell."""
    return EVAL_DIR / f"ho_{prefix}_cmss_{domain}_{model}{suffix}.json"


def interaction() -> tuple[float, float, float, float]:
    """E2 with the same paired construction as the pilot's interaction macro."""
    rng = np.random.default_rng(SEED)
    out = {}
    for domain in ("avut", "music"):
        w, cid = _paired_vector(cell("poscontrol", domain, "vsalm2", "_real"),
                                cell("poscontrol", domain, "vsalm2", "_silent"))
        b, cid_b = _paired_vector(cell("full_poscontrol", domain, "vl2", "_real"),
                                  cell("null_poscontrol", domain, "vl2", "_silent"))
        if not np.array_equal(cid, cid_b):
            raise ValueError(f"{domain}: held-out delivery cells are not item-aligned")
        diff = w - b
        n_clusters = int(cid.max()) + 1
        sums = np.bincount(cid, weights=diff, minlength=n_clusters)
        counts = np.bincount(cid, minlength=n_clusters).astype(float)
        pick = rng.integers(0, n_clusters, size=(N_BOOT, n_clusters))
        out[domain] = (sums[pick].sum(1) / counts[pick].sum(1), float(diff.mean()))
    draws = out["avut"][0] - out["music"][0]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return out["avut"][1] - out["music"][1], float(lo), float(hi), (1 + int((draws <= 0).sum())) / (1 + N_BOOT)


def readings(prefix_map: dict[str, str], domain: str, model: str) -> dict[str, object]:
    """Codes under both nulls, the answer-change rate, and G_A for one cell.

    ``prefix_map`` maps a role to a filename stem so the same code reads pilot or held-out cells.
    """
    t = f"cmss_{domain}_{model}"
    p = {k: EVAL_DIR / v.format(t=t) for k, v in prefix_map.items()}
    a, videos = correctness(p["ar"])
    index = {x: i for i, x in enumerate(sorted(set(videos)))}
    cid = np.array([index[x] for x in videos])
    b, _ = correctness(p["vr"])
    res: dict[str, object] = {}
    for null, floor, vision in (("silent", "as", "vs"), ("shuffled", "ash", "vsh")):
        f, _ = correctness(p[floor])
        v, _ = correctness(p[vision])
        sp = _split_counts(a, f, v, b)
        g = cluster_bootstrap_mean((a - f) * 100.0, cid, n_boot=N_BOOT, seed=SEED)
        e = cluster_bootstrap_mean((sp["C"].astype(float) - sp["C0"].astype(float)) * 100.0, cid,
                                   n_boot=N_BOOT, seed=SEED)
        res[null] = {"G_A": g, "C_minus_C0": e, "code": _reading(g[1], g[2], e[1], e[2]),
                     "C": int(sp["C"].sum()), "C0": int(sp["C0"].sum()), "H": int(sp["H"].sum()),
                     "S": int(sp["S"].sum()), "L": int(sp["L"].sum())}
    pr, ps = _preds(p["ar"]), _preds(p["as"])
    changed = np.array([x != y for x, y in zip(pr, ps, strict=True)], dtype=float) * 100.0
    res["answer_change"] = cluster_bootstrap_mean(changed, cid, n_boot=N_BOOT, seed=SEED)
    codes = (res["silent"]["code"], res["shuffled"]["code"])  # type: ignore[index]
    res["code"] = codes[0] if codes[0] == codes[1] else f"{codes[0]}/{codes[1]}"
    return res


HELDOUT = {"ar": "ho_poscontrol_{t}_real.json", "as": "ho_poscontrol_{t}_silent.json",
           "ash": "ho_shuf_poscontrol_{t}.json", "vr": "ho_avqa_{t}_real.json",
           "vs": "ho_avqa_{t}_silent.json", "vsh": "ho_shuf_avqa_{t}.json"}
PILOT = {"ar": "poscontrol_{t}_real.json", "as": "poscontrol_{t}_silent.json",
         "ash": "shuf_poscontrol_{t}.json", "vr": "avqa_{t}_real.json",
         "vs": "avqa_{t}_silent.json", "vsh": "r2shuf_avqa_{t}.json"}


def main() -> None:
    """Compute the eight endpoints, Holm, and the descriptive readings; write JSON and macros."""
    tests: list[dict[str, object]] = []
    q, cq = _paired_vector(cell("poscontrol", "music", "qwenomni", "_real"),
                           cell("poscontrol", "music", "qwenomni", "_silent"))
    w, cw = _paired_vector(cell("poscontrol", "music", "vsalm2", "_real"),
                           cell("poscontrol", "music", "vsalm2", "_silent"))
    if not np.array_equal(cq, cw):
        raise ValueError("held-out music delivery cells are not item-aligned")
    m, lo, hi = cluster_bootstrap_mean(q - w, cq, n_boot=N_BOOT, seed=SEED)
    tests.append({"id": "E1", "name": "FamilyDiff", "estimate": m, "ci": [lo, hi], "p": p_one(q - w, cq)})
    im, ilo, ihi, ip = interaction()
    tests.append({"id": "E2", "name": "Interaction", "estimate": im, "ci": [ilo, ihi], "p": ip})
    for k, (domain, model) in enumerate((("music", "vl2"), ("music", "qwenomni"),
                                         ("avut", "vsalm2"), ("avut", "qwenomni"))):
        g, cg = _paired_vector(cell("poscontrol", domain, model, "_real"), cell("poscontrol", domain, model, "_silent"))
        m, lo, hi = cluster_bootstrap_mean(g, cg, n_boot=N_BOOT, seed=SEED)
        tests.append({"id": f"E3.{k + 1}", "name": f"G_A {model}/{domain}", "estimate": m, "ci": [lo, hi],
                      "p": p_one(g, cg)})
    for k, model in enumerate(("vsalm2", "qwenomni")):
        a, videos = correctness(cell("poscontrol", "avut", model, "_real"))
        f, _ = correctness(cell("poscontrol", "avut", model, "_silent"))
        v, _ = correctness(cell("avqa", "avut", model, "_silent"))
        index = {x: i for i, x in enumerate(sorted(set(videos)))}
        cid = np.array([index[x] for x in videos])
        e = (((a == 1) & (v == 0)).astype(float) - ((f == 1) & (v == 0)).astype(float)) * 100.0
        m, lo, hi = cluster_bootstrap_mean(e, cid, n_boot=N_BOOT, seed=SEED)
        tests.append({"id": f"E4.{k + 1}", "name": f"C-C0 {model}/avut", "estimate": m, "ci": [lo, hi],
                      "p": p_one(e, cid)})
    order = sorted(range(len(tests)), key=lambda i: float(tests[i]["p"]))  # type: ignore[arg-type]
    alive = True
    for rank, i in enumerate(order):
        alive = alive and float(tests[i]["p"]) <= ALPHA / (len(tests) - rank)  # type: ignore[arg-type]
        tests[i]["holm_reject"] = alive
    rejected = sum(bool(t["holm_reject"]) for t in tests)

    cells: dict[str, object] = {}
    agree = 0
    for domain, model, tag in MODEL_CELLS:
        ho = readings(HELDOUT, domain, model)
        pilot = readings(PILOT, domain, model)
        ho["pilot_code"] = pilot["code"]
        agree += int(ho["code"] == pilot["code"])
        cells[tag] = ho
    tost = {}
    for domain, model, tag in (("music", "vsalm2", "MusicWhisper"), ("avut", "vl2", "AvutBEATs")):
        g, cg = _paired_vector(cell("poscontrol", domain, model, "_real"), cell("poscontrol", domain, model, "_silent"))
        lo90, hi90 = np.percentile(_draws(g, cg), [5, 95])
        tost[tag] = {"ci90": [float(lo90), float(hi90)], "met": bool(lo90 > -3.0 and hi90 < 3.0)}

    result = {"alpha": ALPHA, "n_boot": N_BOOT, "seed": SEED, "tests": tests, "holm_rejections": rejected,
              "cells": cells, "code_agreement_with_pilot": agree, "tost": tost}
    (EVAL_DIR / "heldout_confirm.json").write_text(json.dumps(result, indent=2, default=float) + "\n")

    macros = [f"\\newcommand{{\\HoRejections}}{{{rejected}}}", f"\\newcommand{{\\HoTests}}{{{len(tests)}}}",
              f"\\newcommand{{\\HoCodeAgree}}{{{agree}}}"]
    # LaTeX macro names cannot carry digits, so each endpoint gets a word.
    words = {"E1": "FamilyDiff", "E2": "Interaction", "E3.1": "GaMusicBEATs", "E3.2": "GaMusicQwen",
             "E3.3": "GaAvutWhisper", "E3.4": "GaAvutQwen", "E4.1": "ExAvutWhisper", "E4.2": "ExAvutQwen"}
    for t in tests:
        name = words[str(t["id"])]
        ci = t["ci"]
        macros += [f"\\newcommand{{\\Ho{name}}}{{{float(t['estimate']):+.2f}}}",  # type: ignore[arg-type]
                   f"\\newcommand{{\\Ho{name}CI}}{{[{ci[0]:+.2f}, {ci[1]:+.2f}]}}",  # type: ignore[index]
                   f"\\newcommand{{\\Ho{name}P}}{{{_fmt_p(float(t['p']))}}}",  # type: ignore[arg-type]
                   f"\\newcommand{{\\Ho{name}Rej}}{{{'yes' if t['holm_reject'] else 'no'}}}"]
    for tag, c in cells.items():
        c = dict(c)  # type: ignore[arg-type]
        g = c["silent"]["G_A"]
        e = c["silent"]["C_minus_C0"]
        es = c["shuffled"]["C_minus_C0"]
        ch = c["answer_change"]
        macros += [f"\\newcommand{{\\HoRd{tag}}}{{{c['code']}}}",
                   f"\\newcommand{{\\HoPilotRd{tag}}}{{{c['pilot_code']}}}",
                   f"\\newcommand{{\\HoDeliv{tag}}}{{{g[0]:+.2f}}}",
                   f"\\newcommand{{\\HoDelivCI{tag}}}{{[{g[1]:+.2f}, {g[2]:+.2f}]}}",
                   f"\\newcommand{{\\HoCellEx{tag}}}{{{e[0]:+.2f}}}",
                   f"\\newcommand{{\\HoCellExCI{tag}}}{{[{e[1]:+.2f}, {e[2]:+.2f}]}}",
                   f"\\newcommand{{\\HoExSh{tag}}}{{{es[0]:+.2f}}}",
                   f"\\newcommand{{\\HoExShCI{tag}}}{{[{es[1]:+.2f}, {es[2]:+.2f}]}}",
                   f"\\newcommand{{\\HoAnsChange{tag}}}{{{ch[0]:.1f}}}"]
    for tag, t in tost.items():
        macros += [f"\\newcommand{{\\HoTOSTCI{tag}}}{{[{t['ci90'][0]:+.2f}, {t['ci90'][1]:+.2f}]}}",
                   f"\\newcommand{{\\HoTOST{tag}}}{{{'met' if t['met'] else 'not met'}}}"]
    (OUT_DIR / "numbers_confirm.tex").write_text("\n".join(sorted(macros)) + "\n")
    print(f"Holm: {rejected} of {len(tests)} rejected; codes agree with the pilot in {agree} of 6 cells")
    for t in tests:
        print(f"  {t['id']:5s} {t['name']:24s} {float(t['estimate']):+7.2f} "  # type: ignore[arg-type]
              f"[{t['ci'][0]:+6.2f}, {t['ci'][1]:+6.2f}]  p={float(t['p']):.4f}  reject={t['holm_reject']}")  # type: ignore[index,arg-type]


if __name__ == "__main__":
    main()
