#!/bin/bash
# Build the two venvs for the RagEvals HPC evaluation. Runs INSIDE the PBS job (no Python on the login node).
# Both are venvs over envs/c1 (the HPC copy of the laptop's envPytorch: Python 3.10, torch 2.11.0 cu128) with
# --system-site-packages, so torch comes from c1 and c1 itself is never modified. torch is pinned by constraints.
#   envs/rag     transformers stack, PyMuPDF, RapidOCR, FAISS (stages s1, s2, s3, s4, s5)
#   envs/rag_dl  Docling only (its own transformers pins cannot break the main env); failure here is not fatal
set -u
C1=${HPC_HOME:-/Data3/$USER}/envs/c1/bin/python
R=${HPC_HOME:-/Data3/$USER}/rag
E=${HPC_HOME:-/Data3/$USER}/envs/rag
D=${HPC_HOME:-/Data3/$USER}/envs/rag_dl
mkdir -p $R/out
printf 'torch==2.11.0\ntorchvision==0.26.0\n' > $R/constraints.txt

if [ ! -f $E/.ok ]; then
  echo "setup: building $E"
  [ -d $E ] || $C1 -m venv --system-site-packages $E
  $E/bin/python -m pip install -q --no-cache-dir -c $R/constraints.txt \
    transformers==5.14.1 tokenizers==0.22.2 huggingface_hub==1.24.0 hf-xet accelerate==1.14.0 safetensors \
    sentencepiece pymupdf rapidocr_onnxruntime python-pptx faiss-cpu || exit 1
  if ! $E/bin/python -c "import cv2" 2>/dev/null; then   # opencv-python needs libGL; the headless build does not
    $E/bin/python -m pip uninstall -y -q opencv-python
    $E/bin/python -m pip install -q --no-cache-dir opencv-python-headless || exit 1
  fi
  $E/bin/python -c "import torch, transformers, pymupdf, rapidocr_onnxruntime, scipy, faiss, pptx; \
print('RAG_ENV_OK torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__, \
'pymupdf', pymupdf.__version__)" || exit 1
  $E/bin/python -m pip freeze > $R/out/pip_freeze_rag.txt
  touch $E/.ok
fi

if [ ! -f $D/.ok ] && [ ! -f $D/.failed ]; then
  echo "setup: building $D"
  [ -d $D ] || $C1 -m venv --system-site-packages $D
  if $D/bin/python -m pip install -q --no-cache-dir -c $R/constraints.txt docling \
     && $D/bin/python -c "import docling, torch; from docling.document_converter import DocumentConverter; \
print('DOCLING_ENV_OK torch', torch.__version__)"; then
    $D/bin/python -m pip freeze > $R/out/pip_freeze_docling.txt
    touch $D/.ok
  else
    echo "setup: docling env failed; the Docling parser will be skipped"
    touch $D/.failed
  fi
fi
exit 0
