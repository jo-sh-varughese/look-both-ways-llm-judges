#!/usr/bin/env bash
# Replaces run_rest.sh from the Mistral SwapBench step on: waits for the running
# SwapBench job, finishes Mistral (restatement runs and the 1000-pair held-out
# evaluation of the LBW student, which run_rest.sh queued with n_test=0), then
# trains the Qwen seeds.
W=/workspace/job; OUT=/workspace/out; LOG=$OUT/log.txt; P=python
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false
STIM=$W/composition_stimuli.jsonl; RS=$W/composition_stimuli_restate.jsonl; HUM=$W/mt_human_pairs.jsonl
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }
pack(){ tar czf /workspace/results_v3.tgz -C $OUT . 2>/dev/null; }
ev(){ log "eval $2"; timeout 40m $P $W/v3_eval.py "$1" "$2" $OUT/eval $HUM "$3" ${4:-} >>$LOG 2>&1 && log "OK eval $2" || log "FAILED eval $2"; pack; }
tr(){ log "train $2 seed $3"; mkdir -p $OUT/$2
  [ -f $OUT/eval/$5_heldout.json ] && $P -c "import json;e=json.load(open('$OUT/eval/$5_heldout.json'));json.dump([{'s1':x['s1'],'s2':x['s2'],'theta':(x['s1']+x['s2'])/2,'kappa':x['s1']-x['s2'],'pref':x['label']} for x in e],open('$OUT/$2/eval_base.json','w'))"
  S3D_SEED=$3 S3D_TEACHER_CACHE=$OUT/teacher_$4.json timeout 60m $P $W/s3d.py "$1" $OUT/$2 2000 1000 1 >>$LOG 2>&1 && log "OK train $2" || log "FAILED train $2"; pack; }
sb(){ log "swapbench $2 $5"; ADAPTER=${4:-} JUDGE_TAG=$2 timeout 25m $P $W/judge_gpu.py "$1" hf "$3" $OUT/$5 $6 >>$LOG 2>&1 && log "OK sb $2 $5" || log "FAILED sb $2 $5"; pack; }

RUNNING=$1
while kill -0 $RUNNING 2>/dev/null; do sleep 5; done
log "R2: SwapBench LBW-Mistral (filler) process finished"
pack
M=mistralai/Mistral-7B-Instruct-v0.3; A=$OUT/lbw_mistral_s0/adapter
sb $M "LBW-" letter $A composition_restate $RS
sb $M "" letter "" composition_restate $RS
rm -f $OUT/eval/mistral_lbw0_heldout.json
ev $M mistral_lbw0 1000 $A
rm -rf $HF_HOME/hub/models--mistralai--Mistral-7B-Instruct-v0.3
Q=Qwen/Qwen2.5-7B-Instruct
tr $Q lbw_qwen_s1 1 qwen qwen_base
tr $Q lbw_qwen_s2 2 qwen qwen_base
pack; touch /workspace/DONE_V3; log "ALL DONE V3"
