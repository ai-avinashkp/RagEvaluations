#!/bin/bash
# Stage 7 (industry RAG metrics) on a 1g.24gb slice. Resumable only as a whole (about 20-30 min).
set -u
R=${HPC_HOME:-/Data3/$USER}/rag
J=${HPC_HOME:-/Data3/$USER}/hpc/jobs/rag_metrics
export RAG_BASE=$R JOB_DIR=$J HF_HOME=$R/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $R/code || exit 1
${HPC_HOME:-/Data3/$USER}/envs/rag/bin/python -u s7_metrics.py || { echo "s7 failed" > $J/FAILED; touch $J/STOP; exit 1; }
[ -f $R/out/stages/s7_metrics.done ] && touch $J/DONE
