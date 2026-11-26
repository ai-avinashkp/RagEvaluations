# RagEvals: HPC evaluation results

## 1. Parsing and ingestion

Per-document wall time inside a worker (P0/P1: 6 CPU worker processes on 8 cores; Docling: GPU slice + 8 threads).

| parser | category | docs | pages | s/page | pages/s | OCR pages | errors | chars/page | tables | figures | text el. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| docling | financebench | 84 | 12013 | 0.481 | 2.1 | 0 | 0 | 4642 | 7573 | 28 | 109945 |
| pymupdf_plain | arxiv | 34 | 721 | 0.005 | 189.3 | 0 | 0 | 3094 | 0 | 0 | 721 |
| pymupdf_plain | financebench | 84 | 12013 | 0.002 | 518.5 | 0 | 0 | 3377 | 0 | 0 | 11948 |
| pymupdf_plain | owid | 15 | 15 | 0.000 | 1845022.9 | 0 | 0 | 0 | 0 | 0 | 0 |
| pymupdf_plain | wb_scanned | 10 | 935 | 0.001 | 1357.6 | 0 | 0 | 1122 | 0 | 0 | 529 |
| pymupdf_plain | wb_slides | 4 | 134 | 0.001 | 978.1 | 0 | 0 | 689 | 0 | 0 | 133 |
| pymupdf_plain | worldbank | 23 | 1246 | 0.003 | 368.5 | 0 | 0 | 2636 | 0 | 0 | 1194 |
| ragevals | arxiv | 34 | 721 | 0.331 | 3.0 | 0 | 0 | 3332 | 104 | 305 | 16241 |
| ragevals | financebench | 84 | 12013 | 0.243 | 4.1 | 40 | 0 | 3538 | 4516 | 1358 | 164195 |
| ragevals | owid | 15 | 15 | 1.392 | 0.7 | 15 | 0 | 548 | 0 | 15 | 0 |
| ragevals | wb_scanned | 10 | 935 | 2.017 | 0.5 | 410 | 0 | 1883 | 0 | 13 | 7502 |
| ragevals | wb_slides | 4 | 134 | 0.473 | 2.1 | 2 | 0 | 887 | 40 | 91 | 1174 |
| ragevals | worldbank | 23 | 1246 | 0.317 | 3.2 | 21 | 0 | 3150 | 392 | 1225 | 16828 |

FinanceBench evidence page convention: page = evidence_page_num + 1 (votes {'1': 189}).

Extraction fidelity: share of the numbers / words of FinanceBench's gold evidence passage that the parser recovers on the gold page (and anywhere in the document). Mean % [95% CI].

| subset | parser | n | numbers on gold page | words on gold page | numbers in doc |
|---|---|---|---|---|---|
| all evidence | docling | 189 | 99.4 [99.2, 99.5] | 97.1 [96.0, 98.1] | 100.0 [100.0, 100.0] |
| all evidence | pymupdf_plain | 189 | 100.0 [100.0, 100.0] | 97.9 [96.8, 98.9] | 100.0 [100.0, 100.0] |
| all evidence | ragevals | 189 | 98.3 [97.3, 99.2] | 97.0 [95.7, 98.0] | 99.6 [98.9, 100.0] |
| Docling-covered evidence | docling | 189 | 99.4 [99.3, 99.5] | 97.1 [96.1, 98.1] | 100.0 [100.0, 100.0] |
| Docling-covered evidence | pymupdf_plain | 189 | 100.0 [100.0, 100.0] | 97.9 [96.8, 98.8] | 100.0 [100.0, 100.0] |
| Docling-covered evidence | ragevals | 189 | 98.3 [97.3, 99.2] | 97.0 [95.7, 98.0] | 99.6 [98.8, 100.0] |

## 2. Indexing

| config | docs | chunks | embed s | chunks/s | tokens/s | truncated | dense MiB | BM25 MiB | BM25 build s | peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|---|
| dl_el | 84 | 48086 | 263 | 183 | 43877 | 144 | 94 | 24 | 2.6 | 2.6 |
| dl_w250 | 84 | 36754 | 274 | 134 | 45246 | 0 | 72 | 25 | 2.8 | 2.6 |
| plain_w250 | 170 | 39878 | 353 | 113 | 36167 | 0 | 78 | 30 | 3.5 | 2.6 |
| rv_el | 170 | 59104 | 348 | 170 | 39839 | 525 | 115 | 30 | 3.9 | 2.6 |
| rv_w100 | 170 | 96465 | 344 | 280 | 44868 | 322 | 188 | 38 | 4.3 | 2.6 |
| rv_w250 | 170 | 41209 | 344 | 120 | 42190 | 769 | 80 | 31 | 4.0 | 2.6 |
| rv_w500 | 170 | 23165 | 369 | 63 | 36295 | 1418 | 45 | 26 | 3.7 | 2.6 |

## 3. Retrieval (150 FinanceBench questions)

`page@k`: a gold evidence page is among the top-k retrieved units; `doc@k`: the gold filing is; `MRR`: reciprocal rank of the first gold page (top 20); `ev@5`: share of gold-evidence tokens present in the top-5 text. Mean % [95% CI].

### 3.1 Whole corpus (all documents)

| config | RAG type | n | page@1 | page@5 | page@10 | doc@5 | MRR | ev@5 |
|---|---|---|---|---|---|---|---|---|
| plain_w250 | bm25 | 150 | 8.0 [4.0, 12.7] | 12.0 [7.3, 17.3] | 16.7 [10.7, 22.7] | 49.3 [41.3, 57.3] | 10.4 [6.3, 15.3] | 36.6 [32.5, 40.8] |
| plain_w250 | dense | 150 | 16.7 [11.3, 23.3] | 34.0 [26.7, 41.3] | 44.7 [36.7, 52.7] | 89.3 [84.0, 94.0] | 25.4 [19.6, 31.6] | 56.0 [51.5, 60.6] |
| plain_w250 | hybrid | 150 | 12.7 [7.3, 18.0] | 24.7 [18.0, 32.0] | 36.0 [28.7, 44.0] | 72.0 [64.7, 79.3] | 19.7 [14.7, 25.3] | 49.2 [44.2, 54.1] |
| plain_w250 | hybrid_rerank | 150 | 26.0 [18.7, 32.7] | 53.3 [44.7, 61.3] | 60.0 [52.0, 67.3] | 96.0 [92.7, 98.7] | 37.1 [30.7, 43.7] | 65.8 [61.3, 70.7] |
| rv_el | bm25 | 150 | 7.3 [3.3, 12.0] | 11.3 [6.7, 16.7] | 17.3 [11.3, 23.3] | 45.3 [37.3, 54.0] | 10.0 [6.2, 14.7] | 31.0 [27.4, 34.8] |
| rv_el | dense | 150 | 12.7 [8.0, 18.7] | 27.3 [20.7, 34.7] | 36.7 [29.3, 44.7] | 84.0 [78.0, 89.3] | 20.3 [15.2, 25.8] | 46.7 [42.3, 51.2] |
| rv_el | element_aware | 150 | 8.0 [4.0, 12.7] | 20.0 [13.3, 26.7] | 27.3 [20.0, 34.7] | 68.7 [60.7, 76.0] | 13.0 [8.8, 17.4] | 41.1 [36.6, 45.7] |
| rv_el | element_aware_rerank | 150 | 14.7 [9.3, 20.0] | 26.7 [20.0, 33.3] | 34.0 [26.7, 41.3] | 84.0 [78.0, 89.3] | 20.2 [14.7, 26.1] | 49.7 [45.2, 54.6] |
| rv_el | hybrid | 150 | 8.7 [4.7, 13.3] | 20.0 [14.0, 26.7] | 29.3 [22.0, 36.7] | 68.7 [61.3, 76.0] | 15.0 [10.6, 20.2] | 40.2 [36.1, 44.5] |
| rv_el | hybrid_rerank | 150 | 19.3 [13.3, 26.0] | 34.7 [26.7, 42.0] | 44.0 [36.0, 52.0] | 90.0 [84.7, 94.7] | 26.8 [21.1, 33.0] | 53.5 [49.0, 58.1] |
| rv_w100 | bm25 | 150 | 5.3 [2.0, 9.3] | 12.0 [6.7, 17.3] | 13.3 [8.0, 18.7] | 47.3 [39.3, 55.3] | 8.2 [4.7, 12.1] | 24.7 [21.4, 28.4] |
| rv_w100 | dense | 150 | 13.3 [8.0, 18.7] | 29.3 [22.7, 36.7] | 36.7 [28.7, 44.0] | 91.3 [86.7, 95.3] | 20.5 [15.2, 25.9] | 38.3 [34.6, 42.0] |
| rv_w100 | hybrid | 150 | 10.0 [6.0, 15.3] | 18.7 [12.7, 24.7] | 28.0 [20.7, 34.7] | 71.3 [64.0, 78.0] | 14.9 [10.5, 19.8] | 33.9 [30.3, 37.7] |
| rv_w100 | hybrid_rerank | 150 | 17.3 [11.3, 23.3] | 34.0 [26.7, 42.0] | 40.0 [32.0, 48.0] | 88.7 [84.0, 93.3] | 24.7 [19.2, 30.6] | 40.8 [37.1, 44.6] |
| rv_w100 | parent_child | 150 | 10.7 [6.0, 16.0] | 19.3 [13.3, 26.0] | 30.7 [23.3, 38.0] | 72.7 [64.7, 79.3] | 15.7 [11.1, 20.7] | 58.6 [54.1, 62.8] |
| rv_w250 | bm25 | 150 | 7.3 [3.3, 11.3] | 11.3 [6.7, 16.7] | 13.3 [8.0, 19.3] | 52.0 [44.0, 60.0] | 9.8 [5.7, 14.2] | 36.4 [32.4, 40.5] |
| rv_w250 | dense | 150 | 14.7 [9.3, 20.7] | 30.0 [22.0, 37.3] | 42.7 [34.7, 50.7] | 88.0 [82.7, 92.7] | 22.6 [17.5, 28.3] | 53.5 [49.2, 58.0] |
| rv_w250 | hybrid | 150 | 9.3 [4.7, 14.0] | 19.3 [13.3, 26.0] | 29.3 [22.0, 36.7] | 70.7 [62.7, 78.0] | 15.3 [10.8, 20.1] | 47.4 [42.8, 51.9] |
| rv_w250 | hybrid_rerank | 150 | 18.0 [12.0, 24.7] | 36.7 [29.3, 44.0] | 46.7 [38.0, 54.7] | 92.7 [88.0, 96.7] | 26.9 [21.3, 33.2] | 56.3 [52.0, 61.1] |
| rv_w500 | bm25 | 150 | 8.7 [4.7, 13.3] | 12.7 [7.3, 18.0] | 14.0 [8.7, 19.3] | 52.0 [44.6, 60.0] | 10.8 [6.4, 15.4] | 43.6 [39.5, 47.7] |
| rv_w500 | dense | 150 | 13.3 [8.0, 19.3] | 31.3 [24.0, 38.7] | 42.7 [34.7, 50.7] | 90.7 [86.0, 94.7] | 21.7 [16.2, 27.0] | 59.9 [55.4, 64.3] |
| rv_w500 | hybrid | 150 | 7.3 [3.3, 11.3] | 20.0 [13.3, 26.7] | 28.0 [20.7, 35.3] | 76.0 [68.7, 82.7] | 14.5 [10.3, 18.9] | 52.8 [48.4, 57.4] |
| rv_w500 | hybrid_rerank | 150 | 14.7 [9.3, 20.7] | 34.7 [27.3, 42.7] | 48.0 [40.0, 56.0] | 92.7 [88.7, 96.7] | 24.9 [19.5, 30.5] | 62.2 [57.8, 66.6] |

### 3.2 Parser comparison (corpus = FinanceBench filings Docling covered; same questions)

| config | RAG type | n | page@1 | page@5 | doc@5 | MRR |
|---|---|---|---|---|---|---|
| dl_el | bm25 | 150 | 6.7 [2.7, 10.7] | 14.0 [8.7, 20.0] | 47.3 [39.3, 54.7] | 10.1 [6.4, 14.4] |
| dl_el | dense | 150 | 13.3 [8.0, 18.7] | 22.7 [16.0, 29.3] | 90.0 [84.7, 94.0] | 19.1 [13.7, 24.2] |
| dl_el | element_aware | 150 | 10.7 [6.0, 16.0] | 16.7 [10.7, 22.7] | 67.3 [60.0, 74.7] | 13.8 [9.2, 18.9] |
| dl_el | element_aware_rerank | 150 | 12.0 [7.3, 17.3] | 23.3 [16.7, 30.0] | 87.3 [82.0, 92.7] | 17.4 [12.5, 22.7] |
| dl_el | hybrid | 150 | 8.7 [4.7, 13.3] | 20.7 [14.0, 27.3] | 69.3 [62.0, 76.7] | 15.2 [10.5, 20.3] |
| dl_el | hybrid_rerank | 150 | 12.7 [7.3, 18.0] | 25.3 [19.3, 32.7] | 89.3 [84.0, 94.0] | 18.7 [13.5, 24.0] |
| dl_w250 | bm25 | 150 | 5.3 [2.0, 9.3] | 10.7 [6.0, 15.3] | 48.7 [40.7, 56.7] | 8.3 [4.9, 12.4] |
| dl_w250 | dense | 150 | 14.7 [9.3, 20.7] | 34.7 [27.3, 42.7] | 89.3 [84.0, 94.0] | 24.8 [19.1, 30.1] |
| dl_w250 | hybrid | 150 | 11.3 [6.7, 16.7] | 24.0 [17.3, 30.7] | 78.0 [71.3, 84.0] | 18.1 [13.3, 23.4] |
| dl_w250 | hybrid_rerank | 150 | 25.3 [18.0, 32.7] | 45.3 [38.0, 52.7] | 93.3 [89.3, 96.7] | 33.6 [27.1, 40.0] |
| plain_w250 | bm25 | 150 | 8.0 [4.0, 12.7] | 12.0 [7.3, 17.3] | 50.7 [42.0, 58.7] | 10.5 [6.3, 15.0] |
| plain_w250 | dense | 150 | 16.7 [10.7, 22.7] | 34.0 [26.7, 41.3] | 89.3 [84.0, 94.0] | 25.5 [19.8, 31.0] |
| plain_w250 | hybrid | 150 | 12.0 [6.7, 17.3] | 24.7 [18.0, 31.3] | 72.0 [64.7, 79.3] | 19.3 [14.1, 24.5] |
| plain_w250 | hybrid_rerank | 150 | 26.0 [19.3, 32.7] | 53.3 [45.3, 61.3] | 96.0 [92.7, 98.7] | 37.5 [31.4, 44.1] |
| rv_el | bm25 | 150 | 8.0 [4.0, 12.7] | 11.3 [6.7, 16.7] | 47.3 [39.3, 56.0] | 10.4 [6.4, 15.0] |
| rv_el | dense | 150 | 12.7 [7.3, 18.0] | 28.0 [20.7, 35.3] | 84.7 [78.7, 90.0] | 20.3 [15.3, 25.7] |
| rv_el | element_aware | 150 | 8.0 [4.0, 12.7] | 20.7 [14.7, 26.7] | 68.0 [60.0, 75.3] | 13.1 [9.1, 17.8] |
| rv_el | element_aware_rerank | 150 | 14.0 [8.7, 19.3] | 25.3 [18.7, 32.7] | 83.3 [77.3, 88.7] | 19.4 [13.9, 25.0] |
| rv_el | hybrid | 150 | 8.7 [4.7, 13.3] | 19.3 [13.3, 26.0] | 66.7 [59.3, 74.0] | 15.2 [10.7, 20.2] |
| rv_el | hybrid_rerank | 150 | 19.3 [13.3, 26.0] | 34.7 [27.3, 42.7] | 90.0 [85.3, 94.7] | 26.7 [20.9, 32.9] |
| rv_w100 | bm25 | 150 | 5.3 [2.0, 9.3] | 12.0 [7.3, 17.3] | 48.0 [40.0, 56.0] | 8.3 [4.7, 12.7] |
| rv_w100 | dense | 150 | 13.3 [8.0, 18.7] | 29.3 [22.0, 37.3] | 91.3 [86.7, 95.3] | 20.5 [15.2, 25.8] |
| rv_w100 | hybrid | 150 | 10.0 [5.3, 15.3] | 18.7 [12.7, 24.7] | 71.3 [64.7, 78.7] | 15.0 [10.5, 20.0] |
| rv_w100 | hybrid_rerank | 150 | 17.3 [11.3, 23.3] | 34.7 [27.3, 42.0] | 88.7 [83.3, 93.3] | 24.9 [19.1, 30.8] |
| rv_w100 | parent_child | 150 | 10.7 [6.0, 15.3] | 18.7 [12.7, 24.7] | 72.7 [65.3, 79.3] | 15.7 [11.1, 21.2] |
| rv_w250 | bm25 | 150 | 7.3 [4.0, 12.0] | 11.3 [6.0, 16.7] | 53.3 [45.3, 61.3] | 9.8 [5.9, 14.4] |
| rv_w250 | dense | 150 | 14.7 [9.3, 20.7] | 30.7 [23.3, 38.0] | 88.0 [82.7, 92.7] | 22.6 [17.2, 28.8] |
| rv_w250 | hybrid | 150 | 8.7 [4.0, 13.3] | 19.3 [13.3, 26.0] | 70.0 [62.7, 77.3] | 15.0 [10.7, 20.1] |
| rv_w250 | hybrid_rerank | 150 | 18.7 [12.7, 25.3] | 37.3 [30.0, 45.3] | 92.7 [88.0, 96.7] | 27.4 [21.9, 33.7] |
| rv_w500 | bm25 | 150 | 8.7 [4.7, 13.3] | 12.7 [8.0, 18.0] | 53.3 [45.3, 61.3] | 10.8 [6.5, 15.4] |
| rv_w500 | dense | 150 | 13.3 [8.0, 19.3] | 31.3 [24.0, 39.3] | 90.7 [86.0, 95.3] | 21.5 [16.6, 27.0] |
| rv_w500 | hybrid | 150 | 7.3 [3.3, 11.3] | 20.0 [14.0, 26.7] | 76.0 [69.3, 82.7] | 14.5 [10.3, 19.1] |
| rv_w500 | hybrid_rerank | 150 | 15.3 [10.0, 21.3] | 35.3 [27.3, 43.3] | 92.7 [88.0, 96.7] | 25.4 [19.7, 31.3] |

Paired difference in page@5 (percentage points, 95% bootstrap CI):

| RAG type | comparison | n | delta page@5 |
|---|---|---|---|
| dense | rv_w250 - plain_w250 | 150 | -3.3 [-9.3, +2.7] |
| dense | rv_w250 - dl_w250 | 150 | -4.0 [-11.3, +2.7] |
| bm25 | rv_w250 - plain_w250 | 150 | -0.7 [-3.3, +1.3] |
| bm25 | rv_w250 - dl_w250 | 150 | +0.7 [-1.3, +2.7] |
| hybrid | rv_w250 - plain_w250 | 150 | -5.3 [-10.0, -1.3] |
| hybrid | rv_w250 - dl_w250 | 150 | -4.7 [-10.0, +0.0] |
| hybrid_rerank | rv_w250 - plain_w250 | 150 | -16.0 [-22.7, -10.0] |
| hybrid_rerank | rv_w250 - dl_w250 | 150 | -8.0 [-15.3, -0.7] |

### 3.3 Corpus-size scaling: page@5 (%) vs number of documents searched

N = gold filing(s) + random distractors (mean over 3 seeds for 4/16/64); fb_all = 84 FinanceBench filings; all = whole corpus.

| config | RAG type | n1 | n4 | n16 | n64 | fb_all | all |
|---|---|---|---|---|---|---|---|
| plain_w250 | dense | 49.3 | 48.7 | 47.1 | 41.8 | 34.0 | 34.0 |
| plain_w250 | bm25 | 34.7 | 31.1 | 24.4 | 16.9 | 12.0 | 12.0 |
| plain_w250 | hybrid | 52.0 | 50.2 | 42.9 | 31.8 | 24.7 | 24.7 |
| plain_w250 | hybrid_rerank | 66.7 | 66.4 | 64.9 | 59.8 | 53.3 | 53.3 |
| rv_w250 | dense | 48.7 | 47.6 | 44.7 | 40.2 | 29.3 | 30.0 |
| rv_w250 | bm25 | 30.7 | 27.6 | 22.2 | 15.3 | 11.3 | 11.3 |
| rv_w250 | hybrid | 42.7 | 39.8 | 34.9 | 26.4 | 19.3 | 19.3 |
| rv_w250 | hybrid_rerank | 48.0 | 48.7 | 48.0 | 44.4 | 37.3 | 36.7 |
| rv_el | dense | 48.7 | 47.3 | 43.1 | 36.0 | 28.0 | 27.3 |
| rv_el | bm25 | 32.7 | 29.1 | 21.1 | 15.6 | 11.3 | 11.3 |
| rv_el | hybrid | 48.7 | 44.4 | 37.8 | 27.1 | 19.3 | 20.0 |
| rv_el | hybrid_rerank | 46.7 | 48.4 | 47.6 | 42.9 | 34.7 | 34.7 |
| rv_el | element_aware_rerank | 46.7 | 44.0 | 42.9 | 34.7 | 25.3 | 26.7 |
| rv_w100 | dense | 39.3 | 38.4 | 37.1 | 32.2 | 29.3 | 29.3 |
| rv_w100 | bm25 | 29.3 | 24.7 | 18.4 | 15.1 | 12.0 | 12.0 |
| rv_w100 | hybrid | 43.3 | 40.9 | 35.1 | 25.6 | 18.7 | 18.7 |
| rv_w100 | hybrid_rerank |  |  |  |  | 34.7 | 34.0 |
| rv_w100 | parent_child | 47.3 | 45.1 | 39.1 | 29.8 | 18.7 | 19.3 |
| rv_w500 | dense | 42.7 | 41.6 | 40.2 | 35.8 | 31.3 | 31.3 |
| rv_w500 | bm25 | 30.0 | 26.2 | 21.8 | 15.1 | 12.7 | 12.7 |
| rv_w500 | hybrid | 40.7 | 36.9 | 32.4 | 24.7 | 20.7 | 20.0 |
| rv_w500 | hybrid_rerank |  |  |  |  | 34.7 | 34.7 |

### 3.5 Corrective runs: reranker token limit and BM25 stemming

Base = 512-token reranker, unstemmed BM25. Paired change in page@5 on the same questions.

| variant | config | level | RAG type | n | base page@5 | variant page@5 | delta [95% CI] |
|---|---|---|---|---|---|---|---|
| reranker 1024 tok | dl_el | cmp | bm25 | 150 | 14.0 | 14.0 | +0.0 [+0.0, +0.0] |
| reranker 1024 tok | dl_el | cmp | hybrid | 150 | 20.7 | 20.7 | +0.0 [+0.0, +0.0] |
| reranker 1024 tok | dl_el | cmp | hybrid_rerank | 150 | 25.3 | 32.7 | +7.3 [+2.7, +12.7] |
| reranker 1024 tok | dl_w250 | cmp | bm25 | 150 | 10.7 | 10.7 | +0.0 [+0.0, +0.0] |
| reranker 1024 tok | dl_w250 | cmp | hybrid | 150 | 24.0 | 24.0 | +0.0 [+0.0, +0.0] |
| reranker 1024 tok | dl_w250 | cmp | hybrid_rerank | 150 | 45.3 | 44.0 | -1.3 [-4.7, +2.0] |
| reranker 1024 tok | plain_w250 | all | bm25 | 150 | 12.0 | 12.0 | +0.0 [+0.0, +0.0] |
| reranker 1024 tok | plain_w250 | all | hybrid | 150 | 24.7 | 24.7 | +0.0 [+0.0, +0.0] |
| reranker 1024 tok | plain_w250 | all | hybrid_rerank | 150 | 53.3 | 50.7 | -2.7 [-5.3, -0.7] |
| reranker 1024 tok | plain_w250 | cmp | bm25 | 150 | 12.0 | 12.0 | +0.0 [+0.0, +0.0] |
| reranker 1024 tok | plain_w250 | cmp | hybrid | 150 | 24.7 | 24.7 | +0.0 [+0.0, +0.0] |
| reranker 1024 tok | plain_w250 | cmp | hybrid_rerank | 150 | 53.3 | 50.7 | -2.7 [-5.3, -0.7] |
| reranker 1024 tok | rv_el | all | bm25 | 150 | 11.3 | 11.3 | +0.0 [+0.0, +0.0] |
| reranker 1024 tok | rv_el | all | hybrid | 150 | 20.0 | 20.0 | +0.0 [+0.0, +0.0] |
| reranker 1024 tok | rv_el | all | hybrid_rerank | 150 | 34.7 | 36.0 | +1.3 [-2.7, +5.3] |
| reranker 1024 tok | rv_el | cmp | bm25 | 150 | 11.3 | 11.3 | +0.0 [+0.0, +0.0] |
| reranker 1024 tok | rv_el | cmp | hybrid | 150 | 19.3 | 19.3 | +0.0 [+0.0, +0.0] |
| reranker 1024 tok | rv_el | cmp | hybrid_rerank | 150 | 34.7 | 35.3 | +0.7 [-2.7, +4.0] |
| reranker 1024 tok | rv_w250 | all | bm25 | 150 | 11.3 | 11.3 | +0.0 [+0.0, +0.0] |
| reranker 1024 tok | rv_w250 | all | hybrid | 150 | 19.3 | 19.3 | +0.0 [+0.0, +0.0] |
| reranker 1024 tok | rv_w250 | all | hybrid_rerank | 150 | 36.7 | 44.7 | +8.0 [+2.0, +14.0] |
| reranker 1024 tok | rv_w250 | cmp | bm25 | 150 | 11.3 | 11.3 | +0.0 [+0.0, +0.0] |
| reranker 1024 tok | rv_w250 | cmp | hybrid | 150 | 19.3 | 19.3 | +0.0 [+0.0, +0.0] |
| reranker 1024 tok | rv_w250 | cmp | hybrid_rerank | 150 | 37.3 | 45.3 | +8.0 [+2.0, +14.0] |
| BM25 stemmed | dl_el | cmp | bm25 | 150 | 14.0 | 13.3 | -0.7 [-5.3, +4.0] |
| BM25 stemmed | dl_el | cmp | hybrid | 150 | 20.7 | 21.3 | +0.7 [-4.0, +5.3] |
| BM25 stemmed | dl_el | cmp | hybrid_rerank | 150 | 25.3 | 24.0 | -1.3 [-3.3, +0.0] |
| BM25 stemmed | dl_w250 | cmp | bm25 | 150 | 10.7 | 12.0 | +1.3 [-2.7, +5.3] |
| BM25 stemmed | dl_w250 | cmp | hybrid | 150 | 24.0 | 27.3 | +3.3 [-2.0, +8.7] |
| BM25 stemmed | dl_w250 | cmp | hybrid_rerank | 150 | 45.3 | 45.3 | +0.0 [-3.3, +3.3] |
| BM25 stemmed | plain_w250 | all | bm25 | 150 | 12.0 | 13.3 | +1.3 [-2.7, +5.3] |
| BM25 stemmed | plain_w250 | all | hybrid | 150 | 24.7 | 23.3 | -1.3 [-6.7, +4.0] |
| BM25 stemmed | plain_w250 | all | hybrid_rerank | 150 | 53.3 | 52.0 | -1.3 [-4.7, +2.0] |
| BM25 stemmed | plain_w250 | cmp | bm25 | 150 | 12.0 | 14.0 | +2.0 [-1.3, +6.0] |
| BM25 stemmed | plain_w250 | cmp | hybrid | 150 | 24.7 | 26.0 | +1.3 [-4.0, +7.3] |
| BM25 stemmed | plain_w250 | cmp | hybrid_rerank | 150 | 53.3 | 54.0 | +0.7 [-1.3, +2.7] |
| BM25 stemmed | rv_el | all | bm25 | 150 | 11.3 | 12.7 | +1.3 [-2.0, +4.7] |
| BM25 stemmed | rv_el | all | hybrid | 150 | 20.0 | 20.7 | +0.7 [-4.0, +5.3] |
| BM25 stemmed | rv_el | all | hybrid_rerank | 150 | 34.7 | 35.3 | +0.7 [-2.0, +4.0] |
| BM25 stemmed | rv_el | cmp | bm25 | 150 | 11.3 | 13.3 | +2.0 [-2.0, +6.0] |
| BM25 stemmed | rv_el | cmp | hybrid | 150 | 19.3 | 22.0 | +2.7 [-2.7, +8.0] |
| BM25 stemmed | rv_el | cmp | hybrid_rerank | 150 | 34.7 | 34.7 | +0.0 [-2.7, +2.7] |
| BM25 stemmed | rv_w250 | all | bm25 | 150 | 11.3 | 11.3 | +0.0 [-2.7, +2.7] |
| BM25 stemmed | rv_w250 | all | hybrid | 150 | 19.3 | 20.0 | +0.7 [-4.7, +6.0] |
| BM25 stemmed | rv_w250 | all | hybrid_rerank | 150 | 36.7 | 38.0 | +1.3 [-0.7, +4.0] |
| BM25 stemmed | rv_w250 | cmp | bm25 | 150 | 11.3 | 13.3 | +2.0 [-0.7, +5.3] |
| BM25 stemmed | rv_w250 | cmp | hybrid | 150 | 19.3 | 22.0 | +2.7 [-2.7, +8.0] |
| BM25 stemmed | rv_w250 | cmp | hybrid_rerank | 150 | 37.3 | 40.0 | +2.7 [+0.7, +5.3] |

### 3.4 Query latency on the slice (p50 / p95 ms, batch 1, whole index)

| config | chunks | query embed | dense top-100 | BM25 top-100 | rerank 50 |
|---|---|---|---|---|---|
| dl_el | 48086 | 291.1 / 302.0 | 5.0 / 9.5 | 0.8 / 1.2 | 532.5 / 1070.4 |
| dl_w250 | 36754 | 17.3 / 24.7 | 5.4 / 9.4 | 0.9 / 1.2 | 536.9 / 758.7 |
| plain_w250 | 39878 | 16.9 / 23.9 | 5.2 / 9.5 | 0.8 / 1.2 | 545.6 / 1177.1 |
| rv_el | 59104 | 16.5 / 23.9 | 5.0 / 9.5 | 0.9 / 1.3 | 527.0 / 1113.6 |
| rv_w100 | 96465 | 16.9 / 23.0 | 5.1 / 5.2 | 1.2 / 1.6 | 459.2 / 810.4 |
| rv_w250 | 41209 | 16.0 / 23.7 | 5.0 / 7.0 | 0.8 / 1.0 | 534.4 / 545.7 |
| rv_w500 | 23165 | 17.9 / 25.9 | 4.8 / 7.2 | 0.8 / 1.0 | 512.6 / 584.0 |

## 4. Index scaling beyond the corpus (synthetic, latency and memory only)

| vectors | fp16 GiB | exact GPU p50 ms (batch 1) | p95 | batch-32 q/s |
|---|---|---|---|---|
| 10,000 | 0.02 | 2.49 | 4.74 | 5282 |
| 30,000 | 0.06 | 2.69 | 4.81 | 5905 |
| 100,000 | 0.19 | 2.86 | 4.97 | 6334 |
| 300,000 | 0.57 | 3.31 | 5.45 | 7134 |
| 1,000,000 | 1.91 | 7.24 | 7.26 | 2655 |
| 2,000,000 | 3.81 | 12.01 | 14.22 | 1565 |
| 4,000,000 | does not fit |  |  |  |

| vectors | HNSW build s | ef32 ms | ef32 recall@10 | ef128 ms | ef128 recall@10 |
|---|---|---|---|---|---|
| 10,000 | 0 | 0.07 | 0.923 | 0.16 | 0.993 |
| 100,000 | 4 | 0.12 | 0.908 | 0.33 | 0.991 |
| 300,000 | 16 | 0.17 | 0.892 | 0.49 | 0.985 |

| chunks | BM25 MiB | p50 ms | p95 ms |
|---|---|---|---|
| 10,000 | 8 | 0.2 | 0.3 |
| 100,000 | 75 | 1.2 | 1.5 |
| 300,000 | 223 | 2.9 | 3.8 |
| 1,000,000 | 742 | 10.6 | 13.5 |

## 5. End-to-end answers (deterministic scoring)

`num match`: on questions whose gold answer contains a number, the answer's opening contains that number within 2% (a thousand-fold unit shift is accepted). `F1`: token F1 against the gold answer. These are strict proxies; FinanceBench normally uses an LLM or human judge, so absolute levels are lower bounds and the comparisons between rows are what to read.

| model | setting | params B | n numeric | num match % | token F1 % | refusals % | wall s | gen tok/s | peak VRAM GB |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | closed | 0.60 | 126 | 0.0 [0.0, 0.0] | 1.0 [0.3, 1.8] | 100 | 57 | 21 | 2.2 |
| Qwen3-0.6B | oracle | 0.60 | 126 | 0.0 [0.0, 0.0] | 0.2 [0.0, 0.6] | 99 | 167 | 7 | 7.3 |
| Qwen3-0.6B | rag5 | 0.60 | 126 | 4.8 [1.6, 8.7] | 2.1 [0.7, 3.9] | 94 | 649 | 3 | 7.1 |
| Qwen3-1.7B | closed | 1.72 | 126 | 5.6 [1.6, 9.5] | 4.3 [2.6, 6.2] | 89 | 79 | 36 | 4.5 |
| Qwen3-1.7B | oracle | 1.72 | 126 | 17.5 [11.1, 23.8] | 9.0 [6.5, 11.9] | 21 | 855 | 6 | 7.2 |
| Qwen3-1.7B | rag5 | 1.72 | 126 | 13.5 [7.9, 19.8] | 9.7 [6.9, 12.6] | 20 | 1151 | 4 | 7.7 |
| Qwen3-4B-Instruct-2507 | closed | 4.02 | 126 | 13.5 [7.9, 19.8] | 11.3 [8.6, 14.1] | 41 | 450 | 13 | 7.8 |
| Qwen3-4B-Instruct-2507 | oracle | 4.02 | 126 | 50.8 [42.1, 59.5] | 19.9 [16.8, 23.2] | 15 | 1285 | 12 | 18.7 |
| Qwen3-4B-Instruct-2507 | rag1 | 4.02 | 126 | 19.8 [12.7, 27.0] | 9.4 [6.8, 12.4] | 65 | 110 | 42 | 10.2 |
| Qwen3-4B-Instruct-2507 | rag10 | 4.02 | 126 | 32.5 [24.6, 40.5] | 13.6 [10.5, 16.8] | 41 | 901 | 12 | 21.0 |
| Qwen3-4B-Instruct-2507 | rag3 | 4.02 | 126 | 30.2 [22.2, 38.1] | 12.6 [9.8, 15.5] | 43 | 453 | 21 | 15.2 |
| Qwen3-4B-Instruct-2507 | rag5 | 4.02 | 126 | 34.1 [26.2, 42.1] | 13.4 [10.3, 16.5] | 40 | 821 | 14 | 20.5 |
| Qwen3-4B-Instruct-2507 | rag5_dense | 4.02 | 126 | 27.8 [19.8, 35.7] | 10.3 [7.9, 13.0] | 52 | 688 | 13 | 17.7 |
| Qwen3-4B-Instruct-2507 | rag5_el | 4.02 | 126 | 26.2 [18.3, 34.1] | 11.5 [8.7, 14.5] | 54 | 583 | 15 | 21.0 |
| Qwen3-4B-Instruct-2507 | rag5_n1 | 4.02 | 126 | 32.5 [24.6, 40.5] | 12.5 [9.7, 15.6] | 45 | 796 | 13 | 20.4 |
| Qwen3-4B-Instruct-2507 | rag5_n16 | 4.02 | 126 | 32.5 [24.6, 40.5] | 12.5 [9.8, 15.6] | 42 | 831 | 13 | 20.4 |
| Qwen3-4B | closed | 4.02 | 126 | 10.3 [5.6, 15.9] | 13.6 [10.8, 16.6] | 41 | 32 | 147 | 8.0 |
| Qwen3-4B | oracle | 4.02 | 126 | 50.8 [42.1, 59.5] | 21.8 [18.2, 25.4] | 11 | 407 | 36 | 13.1 |
| Qwen3-4B | rag5 | 4.02 | 126 | 32.5 [24.6, 40.5] | 16.8 [13.8, 20.0] | 36 | 552 | 18 | 20.5 |
| Qwen3-8B | closed | 8.19 | 126 | 21.4 [14.3, 28.6] | 18.7 [15.7, 21.6] | 35 | 78 | 96 | 15.5 |
| Qwen3-8B | oracle | 8.19 | 126 | 46.8 [38.1, 55.6] | 23.0 [19.3, 26.7] | 16 | 377 | 32 | 18.4 |
| Qwen3-8B | rag5 | 8.19 | 126 | 34.1 [26.2, 42.1] | 18.2 [15.2, 21.6] | 40 | 527 | 18 | 21.2 |

## 6. LLM-as-judge (Claude, blind; Gemini check on a stratified sample)

Rubric: `hpc_eval/judge_rubric.md`. Claude judged 2250 of 2250 core-grid answers blind (shuffled, model and setting hidden). Gemini judged 10. Accuracy = share `correct`; lenient = correct + 0.5 partial; hallucination = wrong / (answers that did not refuse). Mean % [95% CI].

| model | setting | n | accuracy | lenient | refused % | hallucination % |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | closed | 150 | 0.0 [0.0, 0.0] | 0.7 [0.0, 1.7] | 99 | 0 |
| Qwen3-0.6B | oracle | 150 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 99 | 100 |
| Qwen3-0.6B | rag5 | 150 | 4.0 [1.3, 7.3] | 4.3 [1.3, 7.7] | 94 | 22 |
| Qwen3-1.7B | closed | 150 | 2.0 [0.0, 4.7] | 3.0 [1.0, 5.7] | 88 | 67 |
| Qwen3-1.7B | oracle | 150 | 14.7 [9.3, 20.7] | 17.7 [12.3, 23.7] | 21 | 74 |
| Qwen3-1.7B | rag5 | 150 | 11.3 [6.7, 16.7] | 14.3 [9.3, 19.7] | 20 | 78 |
| Qwen3-4B | closed | 150 | 14.0 [8.7, 20.0] | 18.7 [13.0, 24.3] | 41 | 60 |
| Qwen3-4B | oracle | 150 | 58.7 [50.7, 66.7] | 64.0 [56.7, 71.3] | 11 | 22 |
| Qwen3-4B | rag5 | 150 | 32.0 [24.7, 40.0] | 35.0 [28.0, 42.7] | 37 | 39 |
| Qwen3-4B-Instruct-2507 | closed | 150 | 13.3 [8.0, 18.7] | 18.0 [12.3, 24.0] | 41 | 61 |
| Qwen3-4B-Instruct-2507 | oracle | 150 | 47.3 [40.0, 56.0] | 50.0 [41.7, 58.0] | 15 | 38 |
| Qwen3-4B-Instruct-2507 | rag5 | 150 | 29.3 [22.0, 36.7] | 33.3 [26.3, 40.7] | 40 | 38 |
| Qwen3-8B | closed | 150 | 16.7 [10.7, 22.7] | 22.0 [16.0, 28.0] | 39 | 55 |
| Qwen3-8B | oracle | 150 | 50.7 [42.0, 58.7] | 53.0 [45.0, 60.3] | 16 | 34 |
| Qwen3-8B | rag5 | 150 | 30.7 [23.3, 38.0] | 34.0 [26.7, 41.7] | 40 | 38 |

Claude vs Gemini on 10 shared items: raw agreement 100.0%, Cohen's kappa 1.000 (4 classes), 1.000 (correct vs not). Accuracy on these items: Claude 0.0%, Gemini 0.0%.

Confusion (rows Claude, columns Gemini):

| Claude \ Gemini | correct | partial | wrong | refused |
|---|---|---|---|---|
| correct | 0 | 0 | 0 | 0 |
| partial | 0 | 0 | 0 | 0 |
| wrong | 0 | 0 | 0 | 0 |
| refused | 0 | 0 | 0 | 10 |

Claude vs Mistral-Small-24B (open-weight, 4-bit) on 2250 items: raw agreement 86.4%, kappa 0.792 (4 classes), 0.716 (correct vs not); unparsed 1.

| model | setting | Claude accuracy | Mistral accuracy |
|---|---|---|---|
| Qwen3-0.6B | closed | 0.0 | 0.0 |
| Qwen3-0.6B | oracle | 0.0 | 0.7 |
| Qwen3-0.6B | rag5 | 4.0 | 4.7 |
| Qwen3-1.7B | closed | 2.0 | 4.0 |
| Qwen3-1.7B | oracle | 14.7 | 51.3 |
| Qwen3-1.7B | rag5 | 11.3 | 43.3 |
| Qwen3-4B | closed | 14.0 | 21.3 |
| Qwen3-4B | oracle | 58.7 | 72.0 |
| Qwen3-4B | rag5 | 32.0 | 38.0 |
| Qwen3-4B-Instruct-2507 | closed | 13.3 | 24.0 |
| Qwen3-4B-Instruct-2507 | oracle | 47.3 | 62.0 |
| Qwen3-4B-Instruct-2507 | rag5 | 29.3 | 38.7 |
| Qwen3-8B | closed | 16.7 | 25.3 |
| Qwen3-8B | oracle | 50.7 | 58.7 |
| Qwen3-8B | rag5 | 30.7 | 37.3 |

Three judges on the 10-item Gemini sample: all agree on 100.0%; Gemini-Mistral kappa 1.000.

Deterministic `num match` vs Claude `correct` on 1890 numeric items: agreement 85.8%; rule-scorer accuracy 22.4% vs judge 21.4%.

## 7. Industry-standard RAG metrics (definitions: `eval_results/METRICS.md`)

### 7.1 Retrieval metrics (whole corpus, 150 questions, %)

| config | RAG type | hit rate (page@5) | MRR | context recall (ev@5) | context precision@5 | nDCG@10 | context relevance |
|---|---|---|---|---|---|---|---|
| plain_w250 | bm25 | 12.0 | 10.4 | 36.6 | 11.9 | 11.5 | 25.8 |
| plain_w250 | dense | 34.0 | 25.4 | 56.0 | 27.0 | 27.5 | 50.6 |
| plain_w250 | hybrid | 24.7 | 19.7 | 49.2 | 21.4 | 21.7 | 45.2 |
| plain_w250 | hybrid_rerank | 53.3 | 37.1 | 65.8 | 39.9 | 40.7 | 67.7 |
| rv_el | bm25 | 11.3 | 10.0 | 31.0 | 12.1 | 11.5 | 22.5 |
| rv_el | dense | 27.3 | 20.3 | 46.7 | 20.7 | 21.9 | 43.4 |
| rv_el | element_aware | 20.0 | 13.0 | 41.1 | 14.4 | 14.9 | 28.8 |
| rv_el | element_aware_rerank | 26.7 | 20.2 | 49.7 | 23.2 | 22.2 | 60.7 |
| rv_el | hybrid | 20.0 | 15.0 | 40.2 | 16.4 | 16.6 | 39.5 |
| rv_el | hybrid_rerank | 34.7 | 26.8 | 53.5 | 28.5 | 28.7 | 63.7 |
| rv_w250 | bm25 | 11.3 | 9.8 | 36.4 | 11.2 | 10.1 | 24.3 |
| rv_w250 | dense | 30.0 | 22.6 | 53.5 | 25.2 | 25.0 | 46.0 |
| rv_w250 | hybrid | 19.3 | 15.3 | 47.4 | 16.9 | 17.2 | 42.1 |
| rv_w250 | hybrid_rerank | 36.7 | 26.9 | 56.3 | 30.1 | 29.2 | 65.7 |
| rv_w500 | bm25 | 12.7 | 10.8 | 43.6 | 12.9 | 11.2 | 23.5 |
| rv_w500 | dense | 31.3 | 21.7 | 59.9 | 27.4 | 23.8 | 42.8 |
| rv_w500 | hybrid | 20.0 | 14.5 | 52.8 | 16.8 | 16.2 | 38.9 |
| rv_w500 | hybrid_rerank | 34.7 | 24.9 | 62.2 | 30.2 | 28.9 | 64.2 |

### 7.2 Generation metrics (answered items unless noted, %)

faithfulness = answer sentences entailed by the context (DeBERTa-v3-large NLI); numeric grounding = answer numbers present in the context; answer relevancy = bge-m3 cosine(question, answer) x 100; citation accuracy = cited passages that are relevant; correctness and hallucination from Claude's blind verdicts (core settings only); correct abstention = refused when the context lacked the evidence; false refusal = refused although it was there.

| model | setting | answered | faithfulness | numeric grounding | answer relevancy | citation accuracy | cites at all | answer correctness | hallucination | correct abstention | false refusal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | oracle | 2 | 0.0 | 100.0 | 62.2 | 100.0 | 50.0 | 0.0 | 100.0 |  | 98.7 |
| Qwen3-0.6B | rag5 | 9 | 50.2 | 92.5 | 59.6 | 47.6 | 77.8 | 4.0 | 22.2 | 98.8 | 88.2 |
| Qwen3-1.7B | oracle | 118 | 43.9 | 64.5 | 49.0 | 100.0 | 95.8 | 14.7 | 73.9 |  | 21.3 |
| Qwen3-1.7B | rag5 | 120 | 55.8 | 84.4 | 49.7 | 34.3 | 95.8 | 11.3 | 78.3 | 26.8 | 11.8 |
| Qwen3-4B | oracle | 133 | 50.4 | 81.3 | 78.7 | 100.0 | 98.5 | 58.7 | 21.8 |  | 11.3 |
| Qwen3-4B | rag5 | 96 | 61.8 | 90.5 | 76.6 | 39.8 | 99.0 | 32.0 | 39.4 | 50.0 | 19.1 |
| Qwen3-4B-Instruct-2507 | oracle | 127 | 51.9 | 80.8 | 71.1 | 100.0 | 99.2 | 47.3 | 38.3 |  | 15.3 |
| Qwen3-4B-Instruct-2507 | rag1 | 53 | 57.7 | 91.3 | 70.3 | 46.2 | 100.0 |  |  | 75.9 | 26.5 |
| Qwen3-4B-Instruct-2507 | rag10 | 88 | 70.6 | 90.5 | 74.0 | 43.1 | 98.9 |  |  | 56.9 | 29.4 |
| Qwen3-4B-Instruct-2507 | rag3 | 85 | 58.7 | 90.7 | 71.3 | 41.1 | 100.0 |  |  | 57.6 | 20.7 |
| Qwen3-4B-Instruct-2507 | rag5 | 90 | 62.6 | 89.8 | 72.2 | 38.2 | 100.0 | 29.3 | 37.8 | 54.9 | 22.1 |
| Qwen3-4B-Instruct-2507 | rag5_dense | 72 | 58.6 | 89.6 | 71.8 | 39.2 | 98.6 |  |  | 65.9 | 32.3 |
| Qwen3-4B-Instruct-2507 | rag5_el | 69 | 67.9 | 90.2 | 72.9 | 41.0 | 97.1 |  |  | 67.7 | 27.5 |
| Qwen3-4B-Instruct-2507 | rag5_n1 | 82 | 59.7 | 88.6 | 70.7 | 50.3 | 100.0 |  |  | 63.9 | 28.2 |
| Qwen3-4B-Instruct-2507 | rag5_n16 | 87 | 60.1 | 86.7 | 71.6 | 47.7 | 100.0 |  |  | 57.1 | 28.7 |
| Qwen3-8B | oracle | 126 | 48.9 | 80.5 | 78.6 | 100.0 | 99.2 | 50.7 | 34.1 |  | 16.0 |
| Qwen3-8B | rag5 | 90 | 55.6 | 88.8 | 78.8 | 46.4 | 98.9 | 30.7 | 37.8 | 58.5 | 17.6 |
