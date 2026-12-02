#!/usr/bin/env bash
# Replaces run_rest2.sh from Qwen seed 1 on. Seed 1 recomputes the teacher, so its
# built-in held-out evaluation can hit the 60-minute timeout; if it does, the saved
# adapter is evaluated with v3_eval.py. Seed 2 reuses the teacher cache.
W=/workspace/job; OUT=/workspace/out; LOG=$OUT/log.txt; P=python
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false
HUM=$W/mt_human_pairs.jsonl
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }
pack(){ tar czf /workspace/results_v3.tgz -C $OUT . 2>/dev/null; }
ev(){ log "eval $2"; timeout 30m $P $W/v3_eval.py "$1" "$2" $OUT/eval $HUM "$3" ${4:-} >>$LOG 2>&1 && log "OK eval $2" || log "FAILED eval $2"; pack; }
Q=Qwen/Qwen2.5-7B-Instruct
fix(){ # seed: evaluate the adapter if the built-in evaluation did not finish
  if [ ! -f $OUT/lbw_qwen_s$1/eval_student.json ] && [ -d $OUT/lbw_qwen_s$1/adapter ]; then
    ev $Q qwen_lbw$1 1000 $OUT/lbw_qwen_s$1/adapter
  fi; }

RUNNING=$1
while kill -0 $RUNNING 2>/dev/null; do sleep 5; done
if [ -f $OUT/lbw_qwen_s1/eval_student.json ]; then log "OK train lbw_qwen_s1"; else log "R3: lbw_qwen_s1 ended without built-in evaluation"; fi
pack
fix 1
log "train lbw_qwen_s2 seed 2"; mkdir -p $OUT/lbw_qwen_s2
cp $OUT/lbw_qwen_s1/eval_base.json $OUT/lbw_qwen_s2/ 2>/dev/null
S3D_SEED=2 S3D_TEACHER_CACHE=$OUT/teacher_qwen.json timeout 75m $P $W/s3d.py $Q $OUT/lbw_qwen_s2 2000 1000 1 >>$LOG 2>&1 && log "OK train lbw_qwen_s2" || log "R3: lbw_qwen_s2 ended without built-in evaluation"
pack
fix 2
pack; touch /workspace/DONE_V3; log "ALL DONE V3"
