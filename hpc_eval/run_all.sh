#!/bin/bash
# RagEvals HPC evaluation: every stage in order on ONE MIG slice (chosen by run_job.sh). Resumable: finished
# stages leave out/stages/<stage>.done and are skipped; unfinished stages resume from their per-unit outputs.
# run_job.sh sends SIGINT 15 min before the walltime; it is forwarded to the running stage, which saves and exits.
# A fatal stage error writes FAILED and STOP in the job folder, so the wrapper does not resubmit a broken run.
set -u
R=${HPC_HOME:-/Data3/$USER}/rag
J=${HPC_HOME:-/Data3/$USER}/hpc/jobs/rag_eval
export RAG_BASE=$R JOB_DIR=$J HF_HOME=$R/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export RAG_DELETE_GENERATORS=1 OMP_NUM_THREADS=8 PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=${HPC_HOME:-/Data3/$USER}/envs/rag/bin/python
PD=${HPC_HOME:-/Data3/$USER}/envs/rag_dl/bin/python
cd $R/code || exit 1
rm -f $R/.sigint
child=0
trap 'echo "run_all: SIGINT, forwarding"; touch $R/.sigint; [ $child -ne 0 ] && kill -INT $child' INT

stage() {  # stage <name> <fatal:1|0> <cmd...>
  local name=$1 fatal=$2; shift 2
  if [ -f $R/out/stages/$name.done ]; then echo "skip $name (done)"; return 0; fi
  echo "=== $name start $(date '+%F %T')"
  "$@" & child=$!
  wait $child; local rc=$?
  while kill -0 $child 2>/dev/null; do wait $child; rc=$?; done
  child=0
  echo "=== $name end rc=$rc $(date '+%F %T')"
  if [ -f $R/.sigint ] || [ -f $J/STOP ]; then echo "stopping after $name"; exit 0; fi
  if [ $rc -ne 0 ] && [ $fatal -eq 1 ]; then
    echo "$name failed rc=$rc" > $J/FAILED; touch $J/STOP; exit 1
  fi
  return 0
}

echo "=== setup start $(date '+%F %T')"
bash setup_env.sh || { echo "setup failed" > $J/FAILED; touch $J/STOP; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# the FinanceBench filings are downloaded on the login node (wget); wait up to 20 min for all 84
for i in $(seq 1 60); do
  [ "$(ls $R/data/raw/financebench_all/*.pdf 2>/dev/null | wc -l)" -ge 84 ] && break
  sleep 20
done
echo "FinanceBench filings present: $(ls $R/data/raw/financebench_all/*.pdf | wc -l) / 84"
stage s1_parse 1 $P -u s1_parse.py --workers 6
[ -f ${HPC_HOME:-/Data3/$USER}/envs/rag_dl/.ok ] && stage s1b_docling 0 $PD -u s1b_docling.py --budget-min 150
stage s3a_parse_eval 1 $P -u s3a_parse_eval.py
stage s2_index 1 $P -u s2_index.py
stage s3_retrieve 1 $P -u s3_retrieve.py
stage s4_systems 0 $P -u s4_systems.py
stage s5_generate 1 $P -u s5_generate.py
du -sh $R/out $R/hf 2>/dev/null
touch $J/DONE
echo "=== all stages done $(date '+%F %T')"
