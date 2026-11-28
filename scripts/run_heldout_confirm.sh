#!/usr/bin/env bash
# Held-out confirmation cells (preregistration.md, 2026-11-28 confirmation entry).
#
# Runs every cell scripts/confirm_heldout.py reads, on the confirmation splits written by
# scripts/prepare_heldout_confirm.py, with each system in its as-run configuration (the grid's
# defaults). Per system and domain: blank and clean video, each with real, silent and shuffled
# audio; for VideoLLaMA2.1-AV also the whole-track real and length-matched silent blank cells
# the interaction needs. Outputs are ho_*; nothing else is written to eval_results.
#
#   CHAIN=vl2|vsalm2|qwen DOMAIN=music|avut GPU=0 [WAIT_FOR="chain vl2 finished"] bash scripts/run_heldout_confirm.sh
set -uo pipefail
ROOT=$REPO_ROOT
R="$ROOT/eval_results"
LOG=/tmp/ho_cells.log
case "${DOMAIN:?set DOMAIN=music|avut}" in
  music) DATA="$ROOT/data/instruct/music_avqa_confirm_300.jsonl"; VIDS="$ROOT/data/raw/music_avqa/videos/MUSIC-AVQA-videos-Real"; FMT=vocab ;;
  avut)  DATA="$ROOT/data/instruct/avut_confirm_300.jsonl"; VIDS="$ROOT/data/avut/videos"; FMT=letter ;;
esac
[ -s "$DATA" ] || { echo "missing $DATA" | tee -a "$LOG"; exit 1; }
if [ -n "${WAIT_FOR:-}" ]; then  # let the sensitivity lane on this GPU finish first
    until grep -qF "$WAIT_FOR" /tmp/r2_cells.log /tmp/r2_cells_b.log 2>/dev/null; do sleep 60; done
fi

start() {
    if [ -s "$1" ]; then echo "[skip] $(basename "$1")" | tee -a "$LOG"; return 1; fi
    echo "[$(date '+%F %T')] [run ] $(basename "$1") gpu=$GPU" | tee -a "$LOG"
}
finish() { echo "[$(date '+%F %T')] DONE exit=$1 -> $(basename "$2")" | tee -a "$LOG"; }

run() {  # run <out> <audio_mode> <blank:0|1> [extra adapter args...]
    local out="$1" mode="$2" blank="$3"; shift 3
    start "$out" || return 0
    local pb=""; [ "$blank" = 1 ] && pb=1
    case "$CHAIN" in
      vl2)
        ( cd $VIDEOLLAMA2_DIR && POS_BLANK=$pb CUDA_VISIBLE_DEVICES="$GPU" \
          $CONDA_ENVS/videollama2/bin/python eval_avqa_5mode.py \
            --model_path DAMO-NLP-SG/VideoLLaMA2.1-7B-AV --eval_data "$DATA" --video_dir "$VIDS" \
            --audio_mode "$mode" --visual_mode clean --visual_severity 1.0 --answer_format "$FMT" \
            "$@" --output "$out" >>"$LOG.vl2.$DOMAIN" 2>&1 ) ;;
      vsalm2)
        POS_BLANK=$pb CUDA_VISIBLE_DEVICES="$GPU" LD_LIBRARY_PATH=$CONDA_ENVS/videosalmonn2/lib \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        $CONDA_ENVS/videosalmonn2/bin/python "$ROOT/scripts/eval_avqa_videosalmonn2.py" \
            --model_path $MODELS_DIR/video-SALMONN2_plus_7B_full \
            --eval_data "$DATA" --video_dir "$VIDS" --audio_mode "$mode" \
            --visual_mode clean --visual_severity 1.0 --answer_format "$FMT" \
            --output "$out" >>"$LOG.vsalm2.$DOMAIN" 2>&1 ;;
      qwen)
        POS_BLANK=$pb CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        $VENV/bin/python "$ROOT/scripts/eval_avqa_qwenomni.py" \
            --eval_data "$DATA" --video_dir "$VIDS" --audio_mode "$mode" \
            --visual_mode clean --visual_severity 1.0 --answer_format "$FMT" \
            --output "$out" >>"$LOG.qwen.$DOMAIN" 2>&1 ;;
    esac
    local rc=$?
    finish "$rc" "$out"
}

M="${CHAIN:?set CHAIN=vl2|vsalm2|qwen}"; [ "$M" = qwen ] && M=qwenomni
T="cmss_${DOMAIN}_${M}"
run "$R/ho_poscontrol_${T}_real.json"   real     1
run "$R/ho_poscontrol_${T}_silent.json" silent   1
run "$R/ho_shuf_poscontrol_${T}.json"   shuffled 1
run "$R/ho_avqa_${T}_real.json"         real     0
run "$R/ho_avqa_${T}_silent.json"       silent   0
run "$R/ho_shuf_avqa_${T}.json"         shuffled 0
if [ "$CHAIN" = vl2 ]; then
    run "$R/ho_full_poscontrol_${T}_real.json"   real   1 --audio_access full
    run "$R/ho_null_poscontrol_${T}_silent.json" silent 1 --null_length matched
fi
echo "[$(date '+%F %T')] held-out chain $CHAIN/$DOMAIN finished" | tee -a "$LOG"
