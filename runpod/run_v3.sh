#!/usr/bin/env bash
# V3 pod job: human validation, seeds + 1000-pair test, Mistral LBW, prompt template 2.
# Env: RPK, RUNPOD_POD_ID, CAP_MIN.  Self-terminates on a broken GPU/env or at the cap.
set -u
W=/workspace/job; OUT=/workspace/out; LOG=$OUT/log.txt
mkdir -p $OUT
export HF_HOME=/workspace/hf HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false
STIM=$W/composition_stimuli.jsonl; RS=$W/composition_stimuli_restate.jsonl; HUM=$W/mt_human_pairs.jsonl
log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a $LOG; }
pack(){ tar czf /workspace/results_v3.tgz -C $OUT . 2>/dev/null; }
die_pod(){ log "TERMINATING POD: $*"; pack
  curl -s -H "Content-Type: application/json" "https://api.runpod.io/graphql?api_key=$RPK" \
    -d "{\"query\":\"mutation { podTerminate(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) }\"}" >/dev/null; exit 1; }
( sleep $(( ${CAP_MIN:-264} * 60 )); die_pod "time cap" ) &

cat > /tmp/t.c <<'C'
#include <dlfcn.h>
int main(){void*h=dlopen("libcuda.so.1",2);if(!h)return 2;int(*i)(unsigned)=dlsym(h,"cuInit");return i(0)==0?0:1;}
C
gcc /tmp/t.c -o /tmp/t -ldl && /tmp/t || die_pod "cuInit failed"
log "GPU ok: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"

log "install (pinned, image torch kept)"
pip install -q "transformers==4.47.1" "peft==0.13.2" "accelerate==1.2.1" "pyarrow==17.0.0" hf_transfer >>$LOG 2>&1
python -c "import torch,sys,transformers,peft; print('torch',torch.__version__,'tf',transformers.__version__,'cuda',torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)" >>$LOG 2>&1 \
  || die_pod "torch cannot use CUDA after install"
P=python
log "env ok"

ev(){ log "eval $2"; timeout 40m $P $W/v3_eval.py "$1" "$2" $OUT/eval $HUM "$3" ${4:-} >>$LOG 2>&1 && log "OK eval $2" || log "FAILED eval $2"; pack; }
tr(){ log "train $2 seed $3"; mkdir -p $OUT/$2
  # reuse the base judge's held-out evaluation (same 1000 pairs) instead of recomputing it
  [ -f $OUT/eval/$5_heldout.json ] && $P -c "import json;e=json.load(open('$OUT/eval/$5_heldout.json'));json.dump([{'s1':x['s1'],'s2':x['s2'],'theta':(x['s1']+x['s2'])/2,'kappa':x['s1']-x['s2'],'pref':x['label']} for x in e],open('$OUT/$2/eval_base.json','w'))"
  S3D_SEED=$3 S3D_TEACHER_CACHE=$OUT/teacher_$4.json timeout 60m $P $W/s3d.py "$1" $OUT/$2 2000 1000 1 >>$LOG 2>&1 && log "OK train $2" || log "FAILED train $2"; pack; }
sb(){ log "swapbench $2"; ADAPTER=${4:-} JUDGE_TAG=$2 timeout 25m $P $W/judge_gpu.py "$1" hf "$3" $OUT/$5 $6 >>$LOG 2>&1 && log "OK sb $2 $5" || log "FAILED sb $2 $5"; pack; }
drop(){ rm -rf $HF_HOME/hub/models--$(echo "$1" | sed 's#/#--#g'); }

# ---------------- Llama-3.1-8B ----------------
L=unsloth/Meta-Llama-3.1-8B-Instruct
cp $W/teacher_llama.json $OUT/teacher_llama.json
ev $L llama_base 1000
ev $L llama_lbw0 1000 $W/adapters/llama/adapter
sb $L "T2-" letter2 "" t2 $STIM
sb $L "T2-LBW-" letter2 $W/adapters/llama/adapter t2 $STIM
tr $L lbw_llama_s1 1 llama llama_base
tr $L lbw_llama_s2 2 llama llama_base
drop $L

# ---------------- Mistral-7B ----------------
M=mistralai/Mistral-7B-Instruct-v0.3
ev $M mistral_base 1000
tr $M lbw_mistral_s0 0 mistral mistral_base
if [ -d $OUT/lbw_mistral_s0/adapter ]; then
  ev $M mistral_lbw0 0 $OUT/lbw_mistral_s0/adapter
  sb $M "LBW-" letter $OUT/lbw_mistral_s0/adapter composition $STIM
  sb $M "LBW-" letter $OUT/lbw_mistral_s0/adapter composition_restate $RS
fi
sb $M "" letter "" composition_restate $RS
drop $M

# ---------------- Qwen2.5-7B ----------------
Q=Qwen/Qwen2.5-7B-Instruct
ev $Q qwen_base 1000
ev $Q qwen_lbw0 1000 $W/adapters/qwen7b/adapter
tr $Q lbw_qwen_s1 1 qwen qwen_base
tr $Q lbw_qwen_s2 2 qwen qwen_base
drop $Q

pack; touch /workspace/DONE_V3; log "ALL DONE V3"
