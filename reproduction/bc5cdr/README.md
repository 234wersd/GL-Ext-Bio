# BC5CDR zero-shot reproduction

We evaluated the published `Ihor/gliner-biomed-large-v1.0` uni-encoder checkpoint (477,981,696 parameters) on all 5,865 sentences in the `tner/bc5cdr` test split. We used the authors' preprocessing and evaluator, a threshold of `0.5`, batch size `1`, and lenient matching. A predicted span must overlap a reference span of the same entity type. [GLiNER-BioMed repository](https://github.com/ds4dh/GLiNER-biomed) · [BC5CDR dataset](https://huggingface.co/datasets/tner/bc5cdr)

| Micro-precision | Micro-recall | Micro-F1 | TP | FP | FN |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 69.50% | 86.54% | 77.0886% | 8,489 | 3,726 | 1,320 |

Micro-F1 rounds to **77.09%**, matching the paper's Table 2 at its reported precision. Inference and decoding took 321.47 seconds on GPU, with a peak PyTorch allocation of 1,909 MiB. [Paper, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC13259603/pdf/#page=7)

## Run

- [Configuration](config.json) records the checkpoint, dataset, and preprocessing revisions.
- [Metrics](metrics.json) contains per-class and aggregate scores, runtime, memory usage, and the paper comparison.
- [Per-sentence results](raw_results.json) contains token offsets and entity labels for each reference and prediction.
