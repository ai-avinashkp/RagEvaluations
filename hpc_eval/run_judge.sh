#!/bin/bash
# Open-weight second judge (stage 6) on the 1g.24gb slice. Adds bitsandbytes to envs/rag if missing, then runs
# s6_judge.py (resumable). STOP file in the job folder stops it after the current batch.
set -u
R=${HPC_HOME:-/Data3/$USER}/rag
J=${HPC_HOME:-/Data3/$USER}/hpc/jobs/rag_judge
export RAG_BASE=$R JOB_DIR=$J HF_HOME=$R/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=${HPC_HOME:-/Data3/$USER}/envs/rag/bin/python
cd $R/code || exit 1
$P -c "import bitsandbytes" 2>/dev/null || $P -m pip install -q --no-cache-dir -c $R/constraints.txt bitsandbytes \
  || { touch $J/STOP; exit 1; }
$P -c "import bitsandbytes, transformers; print('bnb', bitsandbytes.__version__, 'transformers', transformers.__version__)"
$P -u s6_judge.py --batch 16 || { echo "s6_judge failed" > $J/FAILED; touch $J/STOP; exit 1; }
[ -f $R/out/stages/s6_judge.done ] && touch $J/DONE
