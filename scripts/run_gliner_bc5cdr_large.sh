#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SCRIPT_PATH="$SCRIPT_DIR/$(basename -- "${BASH_SOURCE[0]}")"
VLM_PY=${VLM_PY:-$(command -v python || true)}

if [[ ${1:-} == --help ]]; then
    printf 'Usage: bash %s\n' "$SCRIPT_PATH"
    printf 'Starts the official GLiNER-BioMed Large BC5CDR evaluation with nohup.\n'
    exit 0
fi

if [[ ! -x "$VLM_PY" ]]; then
    printf 'Activate the VLM environment or set VLM_PY to its Python executable.\n' >&2
    exit 1
fi

if [[ $# -eq 0 ]]; then
    RESULTS_DIR="$SCRIPT_DIR/../results"
    mkdir -p "$RESULTS_DIR"
    RESULTS_DIR=$(cd -- "$RESULTS_DIR" && pwd)
    RUN_DIR=$(mktemp -d "$RESULTS_DIR/gliner_bc5cdr_large_$(date +%Y%m%d_%H%M%S)_XXXXXX")
    export VLM_PY
    nohup bash "$SCRIPT_PATH" --worker "$RUN_DIR" </dev/null >"$RUN_DIR/run.log" 2>&1 &
    PID=$!
    printf '%s\n' "$PID" >"$RUN_DIR/run.pid"
    printf 'PID %s\nRun directory %s\n' "$PID" "$RUN_DIR"
    printf 'Follow log with\n  tail -F %q\n' "$RUN_DIR/run.log"
    exit 0
fi

if [[ $# -ne 2 || $1 != --worker ]]; then
    printf 'Usage: bash %s\n' "$SCRIPT_PATH" >&2
    exit 2
fi

cd -- "$2"
trap 'status=$?; printf "%s\n" "$status" > exit_code; printf "[%s] Exit status %s\n" "$(date -Is)" "$status"' EXIT
printf '[%s] Starting GLiNER-BioMed Large on BC5CDR Test\n' "$(date -Is)"

"$VLM_PY" -m venv --system-site-packages .venv
PY=.venv/bin/python
"$PY" -m pip install --quiet --disable-pip-version-check \
    'gliner==0.2.21' 'onnxruntime==1.23.2' 'sentencepiece==0.2.3'
AUTHOR_COMMIT=f295279fdc1e8937e66044358871de43bffee529
git init --quiet author
git -C author fetch --quiet --depth 1 https://github.com/ds4dh/GLiNER-biomed.git "$AUTHOR_COMMIT"
git -C author checkout --quiet --detach FETCH_HEAD

export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TQDM_MININTERVAL=15
"$PY" -u - <<'PYTHON'
import json
import runpy
import subprocess
import sys
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from transformers import DebertaV2TokenizerFast


MODEL_ID = "Ihor/gliner-biomed-large-v1.0"
MODEL_REVISION = "f79771210ab2111a2081ef31620fdb7342f602e9"
DATASET_ID = "tner/bc5cdr"
DATASET_REVISION = "564118257f090b2592b7b1607ec60f40948acf1c"
LABEL_REVISION = "f68cdc7"
TOKENIZER_ID = "microsoft/deberta-v3-large"
LABELS = ["Chemical", "Disease"]
TEST_ROWS = 5865
CHUNK_MAX_LENGTH = 512
THRESHOLD = 0.5
DEVICE = "cuda:0"
PAPER_MICRO_F1_PCT = 77.09


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def dataset_file(filename, revision):
    return hf_hub_download(DATASET_ID, filename, repo_type="dataset", revision=revision)


def gold_counts(data):
    return Counter(label for row in data for _, _, label in row["ner"])


versions = {name: version(name) for name in ("torch", "transformers", "gliner", "datasets")}
expected = {"torch": "2.6.0+cu124", "transformers": "4.52.3", "gliner": "0.2.21"}
if sys.version_info[:2] != (3, 10) or any(versions[name] != value for name, value in expected.items()):
    raise RuntimeError(f"Expected Python 3.10 and {expected}, got Python {sys.version.split()[0]} and {versions}")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable in this session")

label_ids = read_json(dataset_file("dataset/label.json", LABEL_REVISION))
expected_label_ids = {"O": 0, "B-Chemical": 1, "B-Disease": 2, "I-Disease": 3, "I-Chemical": 4}
if label_ids != expected_label_ids:
    raise ValueError(f"Unexpected BC5CDR label mapping: {label_ids}")

rows = pq.read_table(dataset_file("bc5cdr/test/0000.parquet", DATASET_REVISION)).to_pylist()
if len(rows) != TEST_ROWS:
    raise ValueError(f"Expected {TEST_ROWS} test rows, found {len(rows)}")
valid_ids = set(label_ids.values())
for row_number, row in enumerate(rows, start=1):
    if len(row["tokens"]) != len(row["tags"]) or not set(row["tags"]).issubset(valid_ids):
        raise ValueError(f"Invalid token/tag data in BC5CDR test row {row_number}")

preprocessing = Path("author/benchmark_data_preprocessing")
convert = runpy.run_path(str(preprocessing / "create_bc5cdr_splits.py"))
convert["process_split"](rows, "test_before_chunk", ".")
original = read_json("test_before_chunk.json")

tokenizer_revision = HfApi().model_info(TOKENIZER_ID).sha
tokenizer = DebertaV2TokenizerFast.from_pretrained(TOKENIZER_ID, revision=tokenizer_revision)
chunk = runpy.run_path(str(preprocessing / "chunk_jsons.py"))["process_instance"]
entity_types = set(LABELS)
test = []
for row in original:
    test.extend(chunk(row, tokenizer, CHUNK_MAX_LENGTH, entity_types))

counts = gold_counts(test)
if (
    len(test) < len(rows)
    or sum(len(row["tokenized_text"]) for row in test) != sum(len(row["tokens"]) for row in rows)
    or counts != gold_counts(original)
    or sorted(counts) != LABELS
):
    raise ValueError("The author's chunking did not preserve the complete BC5CDR test data")
write_json("test.json", test)

official = runpy.run_path("author/evaluation/gliner_evaluator.py")
if official["get_unique_entity_types"]("test.json") != LABELS:
    raise ValueError("The evaluator did not resolve the expected Chemical and Disease labels")

config = {
    "author_commit": subprocess.check_output(["git", "-C", "author", "rev-parse", "HEAD"], text=True).strip(),
    "model": MODEL_ID,
    "model_revision": MODEL_REVISION,
    "encoder": "uni",
    "dataset": DATASET_ID,
    "dataset_revision": DATASET_REVISION,
    "split": "test",
    "label_revision": LABEL_REVISION,
    "tag_ids": label_ids,
    "entity_types": LABELS,
    "source_rows": len(rows),
    "evaluated_chunks": len(test),
    "gold_entities": counts,
    "chunk_tokenizer": TOKENIZER_ID,
    "chunk_tokenizer_revision": tokenizer_revision,
    "chunk_max_length": CHUNK_MAX_LENGTH,
    "threshold": THRESHOLD,
    "batch_size": 1,
    "matching": "lenient_overlap_same_type",
    "flat_ner": False,
    "multi_label": False,
    "python": sys.version.split()[0],
    "packages": versions,
    "device": DEVICE,
    "gpu": torch.cuda.get_device_name(DEVICE),
}
write_json("config.json", config)
print(json.dumps(config, indent=2))

model_dir = Path(snapshot_download(
    MODEL_ID,
    revision=MODEL_REVISION,
    allow_patterns=[
        "gliner_config.json", "pytorch_model.bin", "tokenizer*.json",
        "added_tokens.json", "special_tokens_map.json", "spm.model",
    ],
))
if (model_dir / "pytorch_model.bin").stat().st_size < 1_000_000_000:
    raise ValueError("Unexpected size for the Large checkpoint")
if read_json(model_dir / "gliner_config.json").get("labels_encoder") is not None:
    raise ValueError("Expected the Uni-encoder checkpoint")

load_start = time.perf_counter()
pipeline = official["GLiNEREvaluationPipeline"](str(model_dir), "test.json", DEVICE)
torch.cuda.synchronize(DEVICE)
timing = {"model_load_seconds": time.perf_counter() - load_start}
parameters = sum(parameter.numel() for parameter in pipeline.model.parameters())
if not 470_000_000 <= parameters < 490_000_000:
    raise ValueError(f"Unexpected parameter count for the Large model: {parameters}")
config["model_parameters"] = parameters
config["model_max_length"] = pipeline.model.config.max_len
write_json("config.json", config)

# Measure the original inference loop up to the start of scoring.
evaluator = official["NEREvaluator"]
original_evaluate = evaluator.evaluate


def measured_evaluate(self):
    torch.cuda.synchronize(DEVICE)
    timing.update(
        inference_and_decoding_seconds=time.perf_counter() - inference_start,
        peak_torch_allocated_mib=torch.cuda.max_memory_allocated(DEVICE) / 2**20,
        peak_torch_reserved_mib=torch.cuda.max_memory_reserved(DEVICE) / 2**20,
    )
    return original_evaluate(self)


evaluator.evaluate = measured_evaluate
torch.cuda.reset_peak_memory_stats(DEVICE)
inference_start = time.perf_counter()
metrics = pipeline.run_evaluation(
    threshold=THRESHOLD, batch_size=1, entity_types=LABELS,
    span_evaluation=True, flat_ner=False, multi_label=False,
)
if metrics["total_samples"] != len(test) or len(read_json("raw_results.json")) != len(test):
    raise RuntimeError("The evaluator did not produce results for every test chunk")

micro = metrics["micro_metrics"]
comparison = {
    "paper_table_2_micro_f1_pct": PAPER_MICRO_F1_PCT,
    "observed_micro_f1_pct": round(100 * micro["f1"], 4),
    "difference_percentage_points": round(100 * micro["f1"] - PAPER_MICRO_F1_PCT, 4),
}
metrics.update(config=config, timing=timing, paper_comparison=comparison)
write_json("metrics.json", metrics)
print(json.dumps({"micro_metrics": micro, "timing": timing, **comparison}, indent=2))
PYTHON
