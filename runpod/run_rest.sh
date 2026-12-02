#!/usr/bin/env bash
# Re-ordered tail of the V3 queue: after the Qwen evaluations, stop run_v3.sh and run
# Mistral first (fixed: sentencepiece), then the Qwen seeds while time remains.
W=/workspace/job; OUT=/workspace/out; LOG=$OUT/log.txt; P=python
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false
STIM=$W/composition_stimuli.jsonl; RS=$W/composition_stimuli_restate.jsonl; HUM=$W/mt_human_pairs.jsonl
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }
pack(){ tar czf /workspace/results_v3.tgz -C $OUT . 2>/dev/null; }
until grep -q "OK eval qwen_lbw0\|FAILED eval qwen_lbw0" $LOG; do sleep 15; done
for p in $(pgrep -f "bash run_v3.sh"); do kill -9 $p; done
sleep 2; for p in $(pgrep -f "s3d.py|v3_eval.py|judge_gpu.py"); do kill -9 $p; done
log "R: switched to re-ordered queue (Mistral first)"
ev(){ log "eval $2"; timeout 40m $P $W/v3_eval.py "$1" "$2" $OUT/eval $HUM "$3" ${4:-} >>$LOG 2>&1 && log "OK eval $2" || log "FAILED eval $2"; pack; }
tr(){ log "train $2 seed $3"; mkdir -p $OUT/$2
  [ -f $OUT/eval/$5_heldout.json ] && $P -c "import json;e=json.load(open('$OUT/eval/$5_heldout.json'));json.dump([{'s1':x['s1'],'s2':x['s2'],'theta':(x['s1']+x['s2'])/2,'kappa':x['s1']-x['s2'],'pref':x['label']} for x in e],open('$OUT/$2/eval_base.json','w'))"
  S3D_SEED=$3 S3D_TEACHER_CACHE=$OUT/teacher_$4.json timeout 60m $P $W/s3d.py "$1" $OUT/$2 2000 1000 1 >>$LOG 2>&1 && log "OK train $2" || log "FAILED train $2"; pack; }
sb(){ log "swapbench $2 $5"; ADAPTER=${4:-} JUDGE_TAG=$2 timeout 25m $P $W/judge_gpu.py "$1" hf "$3" $OUT/$5 $6 >>$LOG 2>&1 && log "OK sb $2 $5" || log "FAILED sb $2 $5"; pack; }
rm -rf $HF_HOME/hub/models--Qwen--Qwen2.5-7B-Instruct
M=mistralai/Mistral-7B-Instruct-v0.3
ev $M mistral_base 1000
tr $M lbw_mistral_s0 0 mistral mistral_base
if [ -d $OUT/lbw_mistral_s0/adapter ]; then
  ev $M mistral_lbw0 0 $OUT/lbw_mistral_s0/adapter
  sb $M "LBW-" letter $OUT/lbw_mistral_s0/adapter composition $STIM
  sb $M "LBW-" letter $OUT/lbw_mistral_s0/adapter composition_restate $RS
fi
sb $M "" letter "" composition_restate $RS
rm -rf $HF_HOME/hub/models--mistralai--Mistral-7B-Instruct-v0.3
Q=Qwen/Qwen2.5-7B-Instruct
tr $Q lbw_qwen_s1 1 qwen qwen_base
tr $Q lbw_qwen_s2 2 qwen qwen_base
pack; touch /workspace/DONE_V3; log "ALL DONE V3"
