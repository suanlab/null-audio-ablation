#!/usr/bin/env bash
# Sensitivity cells for the second simulated review (preregistration.md, 2026-11-28 entry).
#
# Pilot items only; no held-out video. Three chains, one per system, each sequential:
#   determinism repeat first, then the null-length / blank-stimulus / clean-shuffled cells.
# Every output gets a new filename (r2rep_, r2null_, r2full_, r2blank_, r2shuf_); nothing
# stored is overwritten. Each environment's pip list is captured when its chain starts.
#
#   CHAIN=vl2|vsalm2|qwen GPU=1 bash scripts/run_round2_cells.sh
set -uo pipefail
ROOT=$REPO_ROOT
R="$ROOT/eval_results"
ENVDIR="$R/r2_env"
LOG=/tmp/r2_cells.log
MUSIC_D="$ROOT/data/instruct/music_avqa_pilot_300.jsonl"
MUSIC_V="$ROOT/data/raw/music_avqa/videos/MUSIC-AVQA-videos-Real"
AVUT_D="$ROOT/data/instruct/avut_pilot_300.jsonl"
AVUT_V="$ROOT/data/avut/videos"
VL2_DIR=$VIDEOLLAMA2_DIR
VL2_PY=$CONDA_ENVS/videollama2/bin/python
VS_PY=$CONDA_ENVS/videosalmonn2/bin/python
QW_PY=$VENV/bin/python
mkdir -p "$ENVDIR"

data() { [ "$1" = music ] && echo "$MUSIC_D" || echo "$AVUT_D"; }
vids() { [ "$1" = music ] && echo "$MUSIC_V" || echo "$AVUT_V"; }
fmt()  { [ "$1" = music ] && echo vocab || echo letter; }

finish() {  # finish <rc> <out>
    echo "[$(date '+%F %T')] DONE exit=$1 -> $(basename "$2")" | tee -a "$LOG"
    [ "$1" = 0 ] && [ -s "$2" ]
}
start() {  # start <out>; returns 1 (skip) if the output exists
    if [ -s "$1" ]; then echo "[skip] $(basename "$1")" | tee -a "$LOG"; return 1; fi
    echo "[$(date '+%F %T')] [run ] $(basename "$1") gpu=${GPU:-?}" | tee -a "$LOG"
}

vl2() {  # vl2 <out> <domain> <audio_mode> <blank:0|1> [extra args...]
    local out="$1" dom="$2" mode="$3" blank="$4"; shift 4
    start "$out" || return 0
    local pb=""; [ "$blank" = 1 ] && pb=1
    ( cd "$VL2_DIR" && POS_BLANK=$pb CUDA_VISIBLE_DEVICES="$GPU" "$VL2_PY" eval_avqa_5mode.py \
        --model_path DAMO-NLP-SG/VideoLLaMA2.1-7B-AV \
        --eval_data "$(data "$dom")" --video_dir "$(vids "$dom")" --audio_mode "$mode" \
        --visual_mode clean --visual_severity 1.0 --answer_format "$(fmt "$dom")" \
        "$@" --output "$out" >>"$LOG.vl2" 2>&1 )
    local rc=$?
    finish "$rc" "$out"
}
vs() {  # vs <out> <domain> <audio_mode> <blank:0|1> [BLANK_STAGE]
    local out="$1" dom="$2" mode="$3" blank="$4" stage="${5:-tensor}"
    start "$out" || return 0
    local pb=""; [ "$blank" = 1 ] && pb=1
    POS_BLANK=$pb BLANK_STAGE="$stage" CUDA_VISIBLE_DEVICES="$GPU" \
    LD_LIBRARY_PATH=$CONDA_ENVS/videosalmonn2/lib \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$VS_PY" "$ROOT/scripts/eval_avqa_videosalmonn2.py" \
        --model_path $MODELS_DIR/video-SALMONN2_plus_7B_full \
        --eval_data "$(data "$dom")" --video_dir "$(vids "$dom")" --audio_mode "$mode" \
        --visual_mode clean --visual_severity 1.0 --answer_format "$(fmt "$dom")" \
        --output "$out" >>"$LOG.vsalm2" 2>&1
    local rc=$?
    finish "$rc" "$out"
}
qw() {  # qw <out> <domain> <audio_mode> <blank:0|1> [BLANK_STAGE]
    local out="$1" dom="$2" mode="$3" blank="$4" stage="${5:-frames}"
    start "$out" || return 0
    local pb=""; [ "$blank" = 1 ] && pb=1
    POS_BLANK=$pb BLANK_STAGE="$stage" CUDA_VISIBLE_DEVICES="$GPU" \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "$QW_PY" "$ROOT/scripts/eval_avqa_qwenomni.py" \
        --eval_data "$(data "$dom")" --video_dir "$(vids "$dom")" --audio_mode "$mode" \
        --visual_mode clean --visual_severity 1.0 --answer_format "$(fmt "$dom")" \
        --output "$out" >>"$LOG.qwen" 2>&1
    local rc=$?
    finish "$rc" "$out"
}

case "${CHAIN:?set CHAIN=vl2|vsalm2|qwen}" in
  vl2)
    "$VL2_PY" -m pip list --format=freeze >"$ENVDIR/videollama2_$(date +%F).txt" 2>/dev/null
    vl2 "$R/r2rep_poscontrol_cmss_avut_vl2_silent.json"   avut  silent 1
    vl2 "$R/r2null_poscontrol_cmss_music_vl2_silent.json" music silent 1 --null_length matched
    vl2 "$R/r2null_poscontrol_cmss_avut_vl2_silent.json"  avut  silent 1 --null_length matched
    vl2 "$R/r2full_avqa_cmss_music_vl2_real.json"         music real   0 --audio_access full
    vl2 "$R/r2full_avqa_cmss_avut_vl2_real.json"          avut  real   0 --audio_access full
    vl2 "$R/r2null_avqa_cmss_music_vl2_silent.json"       music silent 0 --null_length matched
    vl2 "$R/r2null_avqa_cmss_avut_vl2_silent.json"        avut  silent 0 --null_length matched
    vl2 "$R/r2shuf_avqa_cmss_music_vl2.json"              music shuffled 0
    vl2 "$R/r2shuf_avqa_cmss_avut_vl2.json"               avut  shuffled 0
    ;;
  vsalm2)
    "$VS_PY" -m pip list --format=freeze >"$ENVDIR/videosalmonn2_$(date +%F).txt" 2>/dev/null
    vs "$R/r2rep_poscontrol_cmss_music_vsalm2_silent.json"  music silent 1
    vs "$R/r2blank_poscontrol_cmss_music_vsalm2_real.json"  music real   1 frames
    vs "$R/r2blank_poscontrol_cmss_music_vsalm2_silent.json" music silent 1 frames
    vs "$R/r2shuf_avqa_cmss_music_vsalm2.json"              music shuffled 0
    vs "$R/r2shuf_avqa_cmss_avut_vsalm2.json"               avut  shuffled 0
    ;;
  qwen)
    "$QW_PY" -m pip list --format=freeze >"$ENVDIR/qwenomni_$(date +%F).txt" 2>/dev/null
    qw "$R/r2rep_poscontrol_cmss_music_qwenomni_silent.json"   music silent 1
    qw "$R/r2blank_poscontrol_cmss_music_qwenomni_real.json"   music real   1 tensor
    qw "$R/r2blank_poscontrol_cmss_music_qwenomni_silent.json" music silent 1 tensor
    qw "$R/r2shuf_avqa_cmss_music_qwenomni.json"               music shuffled 0
    qw "$R/r2shuf_avqa_cmss_avut_qwenomni.json"                avut  shuffled 0
    ;;
esac
echo "[$(date '+%F %T')] chain $CHAIN finished" | tee -a "$LOG"
