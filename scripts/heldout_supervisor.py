"""Run the held-out confirmation cells to completion on shared GPUs (added 2026-11-28).

``scripts/run_heldout_confirm.sh`` runs each cell once. On GPUs shared with other jobs some runs
failed for lack of memory: two cells never wrote an output (out of memory while loading), and
in four VideoLLaMA2.1-AV cells the adapter caught out-of-memory errors on individual items and
stored empty answers, which score as wrong. Those are failures of the machine, not results, so
they are re-run; the adapters, arguments and items are exactly those frozen in the
preregistration, and every system was shown to be deterministic, so a re-run reproduces every
item that did not fail.

A cell is valid when it has 300 predictions and no empty output, with two exceptions for the
three AVUT items of one long video (QEaL2sMxVfg): they exceed Qwen2.5-Omni's context under every
condition, and given the whole track VideoLLaMA2.1-AV needs more device memory for them than any
shared GPU had free (13 runs; preregistration, 2026-11-29 note). The adapters score them wrong.
An invalid output is moved to ``eval_results/ho_failed/`` (kept, not deleted) before its re-run.
A run starts only on a GPU with enough free memory, and a cell being produced by a process
started earlier is left alone.

Usage::

    python scripts/heldout_supervisor.py            # loop until all 40 cells are valid
    python scripts/heldout_supervisor.py --check    # report validity only
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("$REPO_ROOT")
R = ROOT / "eval_results"
FAILED = R / "ho_failed"
LOG = Path("/tmp/ho_supervisor.log")
LONG_VIDEO_ITEMS = {"51", "52", "53"}  # AVUT video QEaL2sMxVfg; see the module docstring
WHOLE_TRACK_VL2_AVUT = {"ho_full_poscontrol_cmss_avut_vl2_real", "ho_null_poscontrol_cmss_avut_vl2_silent"}
NEED_GB = {"vl2": 26, "vl2_full": 45, "vsalm2": 34, "qwen": 34}


def cells() -> list[dict[str, object]]:
    """Every cell of the confirmation, as run_heldout_confirm.sh defines them."""
    out = []
    for chain, model in (("vl2", "vl2"), ("vsalm2", "vsalm2"), ("qwen", "qwenomni")):
        for domain in ("music", "avut"):
            t = f"cmss_{domain}_{model}"
            spec = [(f"ho_poscontrol_{t}_real", "real", 1, []), (f"ho_poscontrol_{t}_silent", "silent", 1, []),
                    (f"ho_shuf_poscontrol_{t}", "shuffled", 1, []), (f"ho_avqa_{t}_real", "real", 0, []),
                    (f"ho_avqa_{t}_silent", "silent", 0, []), (f"ho_shuf_avqa_{t}", "shuffled", 0, [])]
            if chain == "vl2":
                spec += [(f"ho_full_poscontrol_{t}_real", "real", 1, ["--audio_access", "full"]),
                         (f"ho_null_poscontrol_{t}_silent", "silent", 1, ["--null_length", "matched"])]
            for name, mode, blank, extra in spec:
                out.append({"name": name, "chain": chain, "domain": domain, "mode": mode,
                            "blank": blank, "extra": extra})
    return out


def valid(cell: dict[str, object]) -> bool:
    """300 predictions and no empty output, except Qwen2.5-Omni's three over-context AVUT items."""
    path = R / f"{cell['name']}.json"
    if not path.exists():
        return False
    preds = json.loads(path.read_text())["predictions"]
    empty = {str(p["index"]) for p in preds if not str(p["output"]).strip()}
    qwen_avut = cell["chain"] == "qwen" and cell["domain"] == "avut"
    allowed = LONG_VIDEO_ITEMS if (qwen_avut or cell["name"] in WHOLE_TRACK_VL2_AVUT) else set()
    return len(preds) == 300 and empty <= allowed


def in_progress(cell: dict[str, object]) -> bool:
    """True if some process is already writing this cell."""
    return subprocess.run(["pgrep", "-f", f"--output {R}/{cell['name']}.json"], capture_output=True).returncode == 0


def free_gb() -> dict[int, float]:
    """Free memory per GPU in GB."""
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    out = {}
    for line in q.strip().splitlines():
        i, tot, used = (float(x) for x in line.split(","))
        out[int(i)] = (tot - used) / 1024.0
    return out


def command(cell: dict[str, object], gpu: int, out: Path) -> tuple[list[str], dict[str, str], str | None]:
    """The exact adapter invocation run_heldout_confirm.sh uses for this cell."""
    music = cell["domain"] == "music"
    data = ROOT / "data" / "instruct" / ("music_avqa_confirm_300.jsonl" if music else "avut_confirm_300.jsonl")
    vids = ROOT / "data" / "raw" / "music_avqa" / "videos" / "MUSIC-AVQA-videos-Real" if music else ROOT / "data" / "avut" / "videos"
    fmt = "vocab" if music else "letter"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), POS_BLANK="1" if cell["blank"] else "")
    common = ["--eval_data", str(data), "--video_dir", str(vids), "--audio_mode", str(cell["mode"]),
              "--visual_mode", "clean", "--visual_severity", "1.0", "--answer_format", fmt]
    if cell["chain"] == "vl2":
        return (["$CONDA_ENVS/videollama2/bin/python", "eval_avqa_5mode.py",
                 "--model_path", "DAMO-NLP-SG/VideoLLaMA2.1-7B-AV", *common, *cell["extra"], "--output", str(out)],
                env, "$VIDEOLLAMA2_DIR")
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if cell["chain"] == "vsalm2":
        env["LD_LIBRARY_PATH"] = "$CONDA_ENVS/videosalmonn2/lib"
        return (["$CONDA_ENVS/videosalmonn2/bin/python", str(ROOT / "scripts" / "eval_avqa_videosalmonn2.py"),
                 "--model_path", "$MODELS_DIR/video-SALMONN2_plus_7B_full",
                 *common, "--output", str(out)], env, None)
    return (["$VENV/bin/python", str(ROOT / "scripts" / "eval_avqa_qwenomni.py"),
             *common, "--output", str(out)], env, None)


def log(msg: str) -> None:
    """Append a timestamped line to the supervisor log."""
    with LOG.open("a") as fh:
        fh.write(f"[{time.strftime('%F %T')}] {msg}\n")


def main() -> None:
    """Loop until every cell is valid."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    all_cells = cells()
    if args.check:
        for c in all_cells:
            print(f"{c['name']:45s} {'ok' if valid(c) else ('running' if in_progress(c) else 'MISSING/INVALID')}")
        return
    FAILED.mkdir(exist_ok=True)
    running: dict[str, tuple[subprocess.Popen[bytes], dict[str, object]]] = {}
    attempts: dict[str, int] = {}
    while True:
        for name, (proc, cell) in list(running.items()):
            if proc.poll() is None:
                continue
            del running[name]
            ok = valid(cell)
            log(f"DONE {name} exit={proc.returncode} valid={ok}")
        todo = [c for c in all_cells if not valid(c) and c["name"] not in running and not in_progress(c)]
        if not todo and not running and not any(in_progress(c) for c in all_cells):
            log("all 40 cells valid")
            return
        for cell in todo:
            name = str(cell["name"])
            path = R / f"{name}.json"
            if path.exists():  # invalid output: keep it for the record, then re-run
                k = 1 + max((int(f.name.rsplit(".attempt", 1)[1].split(".")[0])
                             for f in FAILED.glob(f"{name}.attempt*.json")), default=0)  # never overwrite
                shutil.move(str(path), FAILED / f"{name}.attempt{k}.json")
                log(f"moved invalid {name} to ho_failed (attempt {k})")
            if attempts.get(name, 0) >= 4:
                continue
            need = NEED_GB["vl2_full" if "full_poscontrol" in name or "null_poscontrol" in name else str(cell["chain"])]
            gpus = sorted(free_gb().items(), key=lambda kv: -kv[1])
            if not gpus or gpus[0][1] < need:
                continue
            gpu = gpus[0][0]
            cmd, env, cwd = command(cell, gpu, path)
            fh = open(f"/tmp/ho_supervisor.{cell['chain']}.{cell['domain']}.log", "a")  # noqa: SIM115
            fh.write(f"\n===== {name} gpu={gpu} {time.strftime('%F %T')}\n")
            fh.flush()
            running[name] = (subprocess.Popen(cmd, env=env, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT), cell)
            attempts[name] = attempts.get(name, 0) + 1
            log(f"START {name} gpu={gpu} free={gpus[0][1]:.0f}GB attempt={attempts[name]}")
            time.sleep(150)  # let the model load before judging free memory again
            break
        time.sleep(60)


if __name__ == "__main__":
    main()
