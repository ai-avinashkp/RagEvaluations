#!/bin/bash
# Corrective retrieval runs (2026-11-25), queued after rag_eval on the same kind of 1g slice:
#   rr1024   reranker token limit 512 -> 1024 (the project parser's chunks are token-heavy and were cut short)
#   bm25stem BM25 with letter/digit splitting (fy2018 -> fy 2018) and Snowball stemming
# Both on plain_w250, rv_w250, rv_el, dl_w250, dl_el at the whole-corpus and Docling-subset levels.
set -u
R=${HPC_HOME:-/Data3/$USER}/rag
J=${HPC_HOME:-/Data3/$USER}/hpc/jobs/rag_fix
export RAG_BASE=$R JOB_DIR=$J HF_HOME=$R/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1
P=${HPC_HOME:-/Data3/$USER}/envs/rag/bin/python
cd $R/code || exit 1
$P -c "import Stemmer" 2>/dev/null || $P -m pip install -q --no-cache-dir PyStemmer || { touch $J/STOP; exit 1; }
export RAG_CONFIGS=plain_w250,rv_w250,rv_el,dl_w250,dl_el RAG_LEVELS=all,cmp
[ -f $R/out/stages/s3_retrieve_rr1024.done ] || RAG_VARIANT=rr1024 RERANK_MAXLEN=1024 $P -u s3_retrieve.py || { touch $J/STOP; exit 1; }
[ -f $R/out/stages/s3_retrieve_bm25stem.done ] || RAG_VARIANT=bm25stem BM25_MODE=stem $P -u s3_retrieve.py || { touch $J/STOP; exit 1; }
touch $J/DONE
