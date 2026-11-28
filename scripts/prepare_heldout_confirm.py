"""Build the held-out confirmation splits (preregistration, 2026-11-28 confirmation entry).

The pilot splits took whole videos, in a seed-2027 shuffled order, until 300 items. This
continues the same order past the pilot and takes the next untouched videos, whole, until
300 items, so no new selection choice is made. Videos already used for anything are skipped:
the pilot's, and on MUSIC-AVQA also the 1,319 probe clips and the 60-video format/precheck set
(1,361 videos in all). No outcome of any model on these items is read here.

Writes ``data/instruct/{music_avqa,avut}_confirm_300.jsonl`` and a manifest per domain with
the annotation and split hashes, the videos used, and the videos skipped.

Usage::

    python scripts/prepare_heldout_confirm.py            # write both splits
    python scripts/prepare_heldout_confirm.py --list_avut_videos   # AVUT download list only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import prepare_avut as pa  # noqa: E402 - sibling script, same rendering as the pilot
import prepare_music_avqa as pm  # noqa: E402

OUT_DIR = REPO_ROOT / "data" / "instruct"
N_ITEMS = 300


def _take(videos: list[str], by_video: dict[str, list[dict[str, object]]], skip: set[str]) -> list[str]:
    """Whole videos in the given order, skipping used ones, until N_ITEMS items are covered."""
    taken: list[str] = []
    n = 0
    for video in videos:
        if video in skip:
            continue
        if n >= N_ITEMS:
            break
        taken.append(video)
        n += len(by_video[video])
    return taken


def music_used_heldout() -> set[str]:
    """MUSIC-AVQA held-out videos already used: the probe clips and the 60-video set."""
    import encoder_probe  # noqa: PLC0415 - heavy import only needed here

    probe = {Path(p).stem for p, _ in encoder_probe.instrument_labels(1319)}
    sixty = {json.loads(line)["video"].removesuffix(".mp4")
             for line in (OUT_DIR / "music_avqa_format_check_60.jsonl").read_text().splitlines()}
    return probe | sixty


def build_music() -> dict[str, object]:
    """MUSIC-AVQA confirmation split, rendered exactly as the pilot is."""
    records = [r for r in json.loads(pm.SOURCE.read_text()) if not r.get("question_deleted")]
    available = {p.stem for p in pm.VIDEO_DIR.glob("*.mp4")}
    usable = [r for r in records if str(r["video_id"]) in available]
    vocabulary = sorted({str(r["anser"]) for r in records})
    by_video: dict[str, list[dict[str, object]]] = {}
    for record in usable:
        by_video.setdefault(str(record["video_id"]), []).append(record)
    videos = sorted(by_video)
    random.Random(pm.PILOT_SEED).shuffle(videos)
    pilot = {json.loads(line)["video"].removesuffix(".mp4")
             for line in (OUT_DIR / "music_avqa_pilot_300.jsonl").read_text().splitlines()}
    used = music_used_heldout()
    taken = _take(videos, by_video, pilot | used)
    items = [pm.to_conversation(r, vocabulary) for v in taken for r in by_video[v]][:N_ITEMS]
    kept = {str(it["video"]).removesuffix(".mp4") for it in items}
    if kept & (pilot | used):
        raise SystemExit("confirmation split overlaps a used video")
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in items) + "\n"
    (OUT_DIR / "music_avqa_confirm_300.jsonl").write_text(payload)
    return {
        "dataset": "MUSIC-AVQA (Li et al., CVPR 2022)",
        "annotations_sha256": hashlib.sha256(pm.SOURCE.read_bytes()).hexdigest(),
        "seed": pm.PILOT_SEED,
        "rule": "seed-2027 video order of prepare_music_avqa.py, continued past the pilot; "
                "whole videos; pilot, probe and 60-video-set videos skipped",
        "items": len(items),
        "videos": sorted(kept),
        "skipped_pilot_videos": len(pilot),
        "skipped_used_heldout_videos": len(used),
        "split_sha256": hashlib.sha256(payload.encode()).hexdigest(),
    }


def build_avut() -> dict[str, object]:
    """AVUT confirmation split, rendered exactly as the pilot is."""
    records = json.loads(pa.SOURCE.read_text())
    by_video: dict[str, list[dict[str, object]]] = {}
    for record in records:
        by_video.setdefault(Path(str(record["video_path"])).name, []).append(record)
    videos = sorted(by_video)
    random.Random(pa.PILOT_SEED).shuffle(videos)
    pilot = {json.loads(line)["video"] for line in (OUT_DIR / "avut_pilot_300.jsonl").read_text().splitlines()}
    taken = _take(videos, by_video, pilot)
    items = [pa.to_conversation(r) for v in taken for r in by_video[v]][:N_ITEMS]
    kept = {str(it["video"]) for it in items}
    if kept & pilot:
        raise SystemExit("confirmation split overlaps the pilot")
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in items) + "\n"
    (OUT_DIR / "avut_confirm_300.jsonl").write_text(payload)
    return {
        "dataset": "AVUT (Yang et al., EMNLP 2025), AV_Human_filtered_data.json",
        "annotations_sha256": hashlib.sha256(pa.SOURCE.read_bytes()).hexdigest(),
        "seed": pa.PILOT_SEED,
        "rule": "seed-2027 video order of prepare_avut.py, continued past the pilot; whole videos",
        "items": len(items),
        "videos": sorted(kept),
        "skipped_pilot_videos": len(pilot),
        "split_sha256": hashlib.sha256(payload.encode()).hexdigest(),
    }


def main() -> None:
    """Write both confirmation splits and their manifests."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--list_avut_videos", action="store_true", help="print the AVUT videos to fetch, write nothing")
    args = p.parse_args()
    if args.list_avut_videos:
        manifest = json.loads((OUT_DIR / "avut_confirm_300_manifest.json").read_text())
        print("\n".join(manifest["videos"]))
        return
    for name, build in (("music_avqa", build_music), ("avut", build_avut)):
        manifest = build()
        (OUT_DIR / f"{name}_confirm_300_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"{name}: {manifest['items']} items over {len(manifest['videos'])} videos, "
              f"sha256 {manifest['split_sha256'][:12]}")


if __name__ == "__main__":
    main()
