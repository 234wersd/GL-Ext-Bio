"""GLiNER-BioMed 共享续训入口。


    # 默认 B2，保存第 1000、2000、3000 步的检查点
    python -u reproduction/run_continued_training.py

    # 保留 3000 步学习率日程，在第 2000 步停止
    python -u reproduction/run_continued_training.py --stop-steps 2000

    # 加载已有检查点，用自设定阈值重评源验证集
    python -u reproduction/run_continued_training.py --eval-only --checkpoint results/RUN/step_2000.pt --threshold 0.60

    # 在源验证集上扫阈值
    python -u reproduction/run_continued_training.py --eval-only --checkpoint results/RUN/step_2000.pt --sweep-thresholds

    # 锁定检查点后，按原论文 Table 2 设置单独评估 BC5CDR
    python -u reproduction/run_continued_training.py --eval-only --checkpoint results/RUN/step_2000.pt --paper-bc5cdr

将 results/RUN 替换为实际运行目录。DEFAULT_CONFIG 定义共享默认值。
用 --print-config 导出配置，用 --config 读取 JSON 覆盖项，例如学习率和权重衰减。

源验证的类别提示取自各自训练子集的最高频标签。窗口内的所有金标均计分，
未出现在提示中的类别也计入召回分母。
可以，意思很清楚。`mandatory to be unified` 有点生硬，`such as` 已经表示举例，后面可以省掉 `and so on`。更自然的写法是：

Feel free to adjust some training parameters such as the learning rate and weight decay to suit your module.
The values listed here are shared defaults.
"""

import argparse
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import shlex
import sys
import tempfile
import time

from gliner import GLiNER
from gliner.data_processing.collator import DataCollator
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
import torch
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup, set_seed

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from evaluation.gliner_evaluator import NEREvaluator


DEFAULT_CONFIG = {
    "run_name": "B2",
    "model": "Ihor/gliner-biomed-large-v1.0",
    "model_revision": "f79771210ab2111a2081ef31620fdb7342f602e9",
    "model_max_length": 1024,
    "source_text_tokens": 512,
    "medical_json": None,
    "general_json": None,
    "seed": 42,
    "batch_size": 4,
    "gradient_accumulation": 1,
    "precision": "bf16",
    "learning_rate": 1e-5,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "warmup_steps": 300,
    "schedule_steps": 3000,
    "stop_steps": 3000,
    "save_steps": [1000, 2000, 3000],
    "threshold": 0.50,
    "threshold_grid": [step / 100 for step in range(20, 81, 5)],
    "progress_every": 500,
}
# 依次为数据仓库、固定版本、文件名、训练样本数、验证样本数、每 5 个优化步抽取的样本数。
SOURCES = {
    "medical": ("anthonyyazdaniml/gliner-biomed-pre-training", "5732d7e3b39e58eb33c4a611f85338d725f250ed",
                "pre-training.json", 3960, 440, 16),
    "general": ("anthonyyazdaniml/gliner-biomed-post-training", "e35ac4d354e5c72082aa62b4c43a8e8aedb63620",
                "post-training.json", 990, 110, 4),
}
SOURCE_CACHE = ROOT / "data/continued_training_cache"
PAPER_BC5CDR = {
    "dataset": "tner/bc5cdr",
    "dataset_revision": "564118257f090b2592b7b1607ec60f40948acf1c",
    "split": "test",
    "entity_types": ["Chemical", "Disease"],
    "source_rows": 5865,
    "evaluated_chunks": 5865,
    "gold_entities": {"Chemical": 5385, "Disease": 4424},
    "chunk_tokenizer": "microsoft/deberta-v3-large",
    "chunk_tokenizer_revision": "64a8c8eab3e352a784c658aef62be1662607476f",
    "chunk_max_length": 512,
    "model_max_length": 1024,
    "batch_size": 1,
    "threshold": 0.5,
    "matching": "lenient_overlap_same_type",
    "flat_ner": False,
    "multi_label": False,
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def build_model(model, config):
    """在已加载官方权重的模型上接入当前分支的组件。"""
    return model


def select_trainable_parameters(model, config):
    """通过 requires_grad 指定当前分支要训练的模块。"""
    model.requires_grad_(False)
    model.model.span_rep_layer.requires_grad_(True)
    model.model.prompt_rep_layer.requires_grad_(True)


def compute_loss(model, batch, config):
    """返回标量损失张量。B2 沿用 GLiNER 的 Focal Loss 和检查点中的损失配置。"""
    return model(
        **batch, alpha=model.config.loss_alpha, gamma=model.config.loss_gamma,
        label_smoothing=model.config.label_smoothing, reduction=model.config.loss_reduction,
    ).loss


def load_pretrained_model(config, device):
    options = {"revision": config["model_revision"], "max_length": config["model_max_length"], "strict": True}
    try:
        model = GLiNER.from_pretrained(config["model"], local_files_only=True, **options)
    except (LocalEntryNotFoundError, FileNotFoundError):
        model = GLiNER.from_pretrained(config["model"], **options)
    return model.requires_grad_(False).to(device).eval()


def cached_dataset_file(repo, filename, revision, cache_dir=None):
    options = {"revision": revision, "repo_type": "dataset", "cache_dir": cache_dir}
    try:
        return Path(hf_hub_download(repo, filename, local_files_only=True, **options))
    except LocalEntryNotFoundError:
        return Path(hf_hub_download(repo, filename, **options))


def source_path(source, config):
    if config[f"{source}_json"]:
        return Path(config[f"{source}_json"]).resolve()
    repo, revision, filename, *_ = SOURCES[source]
    return cached_dataset_file(repo, filename, revision, SOURCE_CACHE)


def load_paper_bc5cdr():
    from pyarrow import parquet
    from transformers import DebertaV2TokenizerFast

    from benchmark_data_preprocessing.chunk_jsons import process_instance
    from benchmark_data_preprocessing.create_bc5cdr_splits import convert_tags_to_spans

    config = PAPER_BC5CDR
    path = cached_dataset_file(config["dataset"], "bc5cdr/test/0000.parquet", config["dataset_revision"])
    source = parquet.read_table(path).to_pylist()
    if len(source) != config["source_rows"]:
        raise ValueError("BC5CDR source row count differs from the paper protocol")
    tokenizer = DebertaV2TokenizerFast.from_pretrained(
        config["chunk_tokenizer"], revision=config["chunk_tokenizer_revision"],
    )
    labels = set(config["entity_types"])
    rows = []
    for raw in source:
        row = {"tokenized_text": raw["tokens"], "ner": convert_tags_to_spans(raw["tags"])}
        rows.extend(process_instance(row, tokenizer, config["chunk_max_length"], labels))
    gold = Counter(label for row in rows for _, _, label in row["ner"])
    if len(rows) != config["evaluated_chunks"] or gold != config["gold_entities"]:
        raise ValueError("BC5CDR chunk or gold counts differ from the paper protocol")
    return rows, path


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as reader:
        for block in iter(lambda: reader.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_source_row(raw, tokenizer, token_budget, source, index):
    words = raw["tokenized_text"]
    if not words or not all(isinstance(word, str) for word in words):
        raise ValueError(f"{source} row {index} has invalid tokens")
    encoded = tokenizer(words, is_split_into_words=True, add_special_tokens=False,
                        max_length=token_budget + 1, truncation=True)
    # 在词边界截断，确保保留的完整词都在子词预算内。
    cutoff = encoded.word_ids()[-1] if len(encoded.input_ids) > token_budget else len(words)
    spans = []
    for start, end, label in raw["ner"]:
        start, end = int(start), int(end)
        if not 0 <= start <= end < len(words) or not isinstance(label, str) or not label.strip():
            raise ValueError(f"{source} row {index} has an invalid NER annotation")
        if end < cutoff:
            spans.append((start, end, label))
    return {"tokenized_text": words[:cutoff], "ner": list(dict.fromkeys(spans)),
            "negatives": raw.get("negatives") or [], "document_id": f"{source}:{index}",
            "chunk_index": 0}, len(words) - cutoff


def load_sources(model, config):
    train, validation, manifest = [], {}, {}
    tokenizer = model.data_processor.transformer_tokenizer
    tokenizer.model_max_length = config["model_max_length"]
    for offset, (source, (repo, revision, _, train_size, val_size, _)) in enumerate(SOURCES.items()):
        path = source_path(source, config)
        print(f"Loading {source} source from {path}", flush=True)
        raw = read_json(path)
        positions = random.Random(config["seed"] + offset).sample(range(len(raw)), train_size + val_size)
        prepared = [prepare_source_row(raw[i], tokenizer, config["source_text_tokens"], source, i) for i in positions]
        rows, clipped_words = zip(*prepared, strict=True)
        source_train, source_val = rows[:train_size], rows[train_size:]
        counts = Counter(label for row in source_train for _, _, label in row["ner"])
        # 只用当前源语料的训练标注选出验证时的类别提示。
        labels = sorted(counts, key=lambda label: (-counts[label], label))[:int(model.config.max_types)]
        if not labels:
            raise ValueError(f"No training labels found for {source}")
        label_set = set(labels)
        manifest[source] = {
            "repo": repo, "revision": revision, "path": str(path),
            "file_sha256": file_sha256(path),
            "train_ids": positions[:train_size], "validation_ids": positions[train_size:],
            "validation_labels": labels, "validation_gold": sum(len(row["ner"]) for row in source_val),
            "validation_prompted_gold": sum(span[2] in label_set for row in source_val for span in row["ner"]),
            "train_rows_with_truncated_text": sum(n > 0 for n in clipped_words[:train_size]),
            "validation_rows_with_truncated_text": sum(n > 0 for n in clipped_words[train_size:]),
        }
        train.extend(source_train)
        validation[source] = source_val
        del raw
    return train, validation, manifest


def make_batches(config):
    """在各语料内打乱抽样，再按 16:4 组块并打乱块内样本。"""
    block_rng = random.Random(config["seed"])
    start = 0
    streams = {}
    for offset, (source, (_, _, _, size, _, _)) in enumerate(SOURCES.items()):
        streams[source] = shuffled_passes(range(start, start + size), config["seed"] + offset + 1)
        start += size
    batches = []
    for _ in range(math.ceil(config["schedule_steps"] / 5)):
        block = []
        for source, (*_, count) in SOURCES.items():
            block.extend(next(streams[source]) for _ in range(count))
        block_rng.shuffle(block)
        batch_size = config["batch_size"]
        batches.extend(block[i:i + batch_size] for i in range(0, len(block), batch_size))
    return batches[:config["schedule_steps"] * config["gradient_accumulation"]]


def shuffled_passes(indices, seed):
    rng = random.Random(seed)
    while True:
        order = list(indices)
        rng.shuffle(order)
        yield from order


def collate_train(model, rows, fallback_label):
    # 打乱前先排序，确保同一种子可在不同进程中复现类别提示顺序。
    batch_labels = {span[2] for row in rows for span in row["ner"]}
    cap = int(model.config.max_types)
    entity_types = []
    for row in rows:
        positives = {span[2] for span in row["ner"]}
        labels = sorted(positives)
        random.shuffle(labels)
        labels = labels[:cap]
        negatives = sorted(set(row["negatives"] or batch_labels) - positives)
        random.shuffle(negatives)
        if not row["negatives"]:
            negatives = negatives[:len(row["ner"]) * random.randint(0, int(model.config.max_neg_type_ratio))]
        labels.extend(negatives[:cap - len(labels)])
        random.shuffle(labels)
        entity_types.append(labels or [fallback_label])
    collator = DataCollator(model.config, data_processor=model.data_processor,
                           prepare_labels=True, entity_types=entity_types)
    return collator(rows)


@torch.no_grad()
def evaluate_rows(model, rows, labels, run_dir, split, thresholds, progress_every, *, protocol=None):
    config = protocol or {"batch_size": 1, "flat_ner": False, "multi_label": False}
    run_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    collator = DataCollator(model.config, data_processor=model.data_processor, entity_types=labels,
                           return_tokens=True, return_id_to_classes=True, prepare_labels=False)
    loader = DataLoader(rows, batch_size=config["batch_size"], collate_fn=collator)
    predictions = {threshold: [] for threshold in thresholds}
    decode_seconds = dict.fromkeys(thresholds, 0.0)
    processed = 0
    started = time.perf_counter()
    for batch in loader:
        tokens = batch.pop("tokens")
        classes = batch.pop("id_to_classes")
        logits = model(**{key: value.to(model.device) for key, value in batch.items()}).logits
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        for threshold in thresholds:
            decode_started = time.perf_counter()
            predictions[threshold].extend(model.decoder.decode(
                tokens, classes, logits, threshold=threshold,
                flat_ner=config["flat_ner"], multi_label=config["multi_label"],
            ))
            decode_seconds[threshold] += time.perf_counter() - decode_started
        processed += len(tokens)
        if processed % progress_every == 0 or processed == len(rows):
            print(f"{split} inference: {processed}/{len(rows)} inputs", flush=True)
    inference_seconds = time.perf_counter() - started - sum(decode_seconds.values())

    gold = [[(start, end, None, label) for start, end, label in row["ner"]] for row in rows]
    scores = {}
    for threshold in thresholds:
        score_started = time.perf_counter()
        if len(predictions[threshold]) != len(gold):
            raise ValueError(f"{split} prediction count differs from gold count")
        evaluator = NEREvaluator(rows, gold, predictions[threshold], span_based=True)
        # 用官方评估器计分，由本入口为各阈值指定预测文件路径。
        metrics = evaluator._calculate_metrics()
        raw_path = run_dir / f"{split}_{threshold}_raw_results.json"
        raw = []
        for row, comparison in zip(rows, evaluator.raw_comparisons, strict=True):
            context = {key: row[key] for key in ("pmid", "document_id", "chunk_index", "word_start_in_document")
                       if key in row}
            if "chunk_index" in row:
                context["tokenized_text"] = row["tokenized_text"]
            raw.append({**comparison, **context})
        write_json(raw_path, raw)
        micro = metrics["micro"]
        scores[str(threshold)] = {
            "thresholds": dict.fromkeys(labels, threshold),
            "decode_and_score_seconds": decode_seconds[threshold] + time.perf_counter() - score_started,
            "raw_predictions": str(raw_path),
            "relaxed_micro": micro,
        }
        print(f"{split} {threshold:g}: P {micro['precision']:.4%}, R {micro['recall']:.4%}, F1 {micro['f1']:.4%}",
              flush=True)
    return {"inference_seconds": inference_seconds, "scores": scores}


def evaluate_sources(model, validation, manifest, config, run_dir, sweep=False):
    fixed = config["threshold"]
    thresholds = sorted({fixed, *(config["threshold_grid"] if sweep else [])})
    model.eval()
    results = {
        source: evaluate_rows(model, rows, manifest[source]["validation_labels"], run_dir / source,
                              source, thresholds, config["progress_every"])
        for source, rows in validation.items()
    }
    combined = {}
    for value in thresholds:
        key = str(value)
        parts = [record["scores"][key]["relaxed_micro"] for record in results.values()]
        tp, fp, fn = (sum(part[k] for part in parts) for k in ("tp", "fp", "fn"))
        combined[key] = {"tp": tp, "fp": fp, "fn": fn, "support": tp + fn,
                         "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
                         "f1": 2 * tp / max(1, 2 * tp + fp + fn)}
    report = {"fixed_threshold": fixed, "combined_relaxed_micro": combined, "by_source": results}
    if sweep:
        report["selected_source_validation_threshold"] = min(
            thresholds, key=lambda value: (-combined[str(value)]["f1"], abs(value - fixed), value),
        )
    write_json(run_dir / "metrics.json", report)
    p, r, f1 = (combined[str(fixed)][key] for key in ("precision", "recall", "f1"))
    print(f"Source validation at {fixed:g}: P {p:.4%}, R {r:.4%}, F1 {f1:.4%}", flush=True)


def fit(model, parameters, train, validation, batches, manifest, config, args, run_dir, saved):
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = get_cosine_schedule_with_warmup(optimizer, config["warmup_steps"], config["schedule_steps"])
    device = model.device
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    start_step = saved["step"] if saved else 0
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        random.setstate(saved["python_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if cuda_devices:
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
    stop = min(2, config["stop_steps"]) if args.smoke else config["stop_steps"]
    accumulation = config["gradient_accumulation"]
    loader = iter(DataLoader(
        train, batch_sampler=batches[start_step * accumulation:stop * accumulation],
        generator=torch.Generator().manual_seed(config["seed"]),
        collate_fn=lambda rows: collate_train(model, rows, manifest["medical"]["validation_labels"][0]),
    ))
    started = time.perf_counter()
    initial_parameters = [param.detach().clone() for param in parameters] if args.smoke else []
    for step in range(start_step + 1, stop + 1):
        model.train()
        for module in (model.model.token_rep_layer, getattr(model.model, "rnn", None)):
            if module is not None and not any(p.requires_grad for p in module.parameters()):
                module.eval()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(accumulation):
            batch = {key: value.to(device) for key, value in next(loader).items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config["precision"] == "bf16"):
                loss = compute_loss(model, batch, config) / accumulation
            loss.backward()
            total_loss += loss.detach().item()
        if not math.isfinite(total_loss):
            raise RuntimeError(f"Non-finite loss at optimizer step {step}")
        grad_norm = torch.nn.utils.clip_grad_norm_(parameters, config["max_grad_norm"], error_if_nonfinite=True)
        lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        if args.smoke or step == start_step + 1 or step % config["progress_every"] == 0 or step == stop:
            print(f"Step {step}/{stop}: loss {total_loss:.5g}, grad {grad_norm.item():.5g}, lr {lr:.5g}", flush=True)
        if not args.smoke and step in config["save_steps"]:
            final_path = run_dir / f"step_{step}.pt"
            temporary = final_path.with_suffix(".tmp")
            torch.save({
                "step": step, "config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "data": data_identity(manifest), "device_type": device.type,
                "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if cuda_devices else None,
            }, temporary)
            temporary.replace(final_path)
            with torch.random.fork_rng(devices=cuda_devices):
                evaluate_sources(model, validation, manifest, config, run_dir / f"validation_{step}")
    completion = {"optimizer_steps": stop, "smoke": args.smoke, "wall_seconds": time.perf_counter() - started}
    if args.smoke:
        max_update = max((param.detach() - initial).abs().max().item()
                         for param, initial in zip(parameters, initial_parameters, strict=True))
        if (stop >= 2 or config["warmup_steps"] == 0) and not 0 < max_update < math.inf:
            raise RuntimeError("No finite parameter update during the smoke check")
        completion["max_parameter_update"] = max_update
        print(f"Smoke check: maximum trainable parameter update {max_update:.5g}", flush=True)
    write_json(run_dir / "completion.json", completion)


def data_identity(manifest):
    return {source: {key: row[key] for key in ("file_sha256", "train_ids", "validation_ids", "validation_labels")}
            for source, row in manifest.items()}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="JSON overrides for the shared defaults")
    parser.add_argument("--print-config", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path, help="Saved step_*.pt to evaluate")
    parser.add_argument("--resume", type=Path, help="Continue a saved step_*.pt with the original optimizer and LR schedule")
    parser.add_argument("--smoke", action="store_true", help="Run at most two real optimizer steps without checkpoints")
    parser.add_argument("--schedule-steps", type=int)
    parser.add_argument("--stop-steps", type=int)
    parser.add_argument("--save-steps", type=int, nargs="+")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--sweep-thresholds", action="store_true", help="Sweep the source validation threshold grid")
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--benchmark-json", type=Path, help="Prepared target test JSON with tokenized_text and ner")
    targets.add_argument("--paper-bc5cdr", action="store_true", help="Separate BC5CDR report with the Table 2 protocol")
    parser.add_argument("--entity-types", nargs="+", help="Published target label names, with --benchmark-json")
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda:0"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    return parser, parser.parse_args()


def resolve_config(parser, args, saved):
    if args.checkpoint and not args.eval_only:
        parser.error("--checkpoint is for --eval-only. Use --resume to restore training state.")
    if args.resume and (args.eval_only or args.smoke):
        parser.error("--resume is for a training run")
    if (args.benchmark_json or args.paper_bc5cdr or args.sweep_thresholds) and not args.eval_only:
        parser.error("Target evaluation and threshold sweeps are separate --eval-only runs")
    if args.sweep_thresholds and (args.benchmark_json or args.paper_bc5cdr):
        parser.error("Threshold sweeps use source validation only")
    if bool(args.benchmark_json) != bool(args.entity_types):
        parser.error("--benchmark-json and --entity-types are required together")
    overrides = read_json(args.config) if args.config else {}
    if unknown := overrides.keys() - DEFAULT_CONFIG.keys():
        parser.error(f"Unknown config settings: {sorted(unknown)}")
    config = {**DEFAULT_CONFIG, **(saved["config"] if saved else {}), **overrides}
    for key in ("schedule_steps", "stop_steps", "save_steps", "threshold"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.print_config:
        print(json.dumps(config, indent=2))
        return config
    if not (0 <= config["warmup_steps"] < config["schedule_steps"] and 1 <= config["stop_steps"] <= config["schedule_steps"]):
        parser.error("Require 0 <= warmup < schedule and 1 <= stop <= schedule")
    if any(step < 1 for step in config["save_steps"]):
        parser.error("Save steps must be positive")
    if config["batch_size"] < 1 or config["batch_size"] * config["gradient_accumulation"] != 4:
        parser.error("The effective batch size must be four to use exactly 20 rows per five optimizer steps")
    if config["precision"] not in ("fp32", "bf16") or not 0 < config["source_text_tokens"] < config["model_max_length"]:
        parser.error("Use fp32 or bf16 and leave space for label prompts in the model input")
    if not all(0 <= value <= 1 for value in (config["threshold"], *config["threshold_grid"])):
        parser.error("Thresholds must be between 0 and 1")
    if config["progress_every"] < 1:
        parser.error("progress_every must be positive")
    if args.resume:
        adjustable = {"stop_steps", "save_steps", "progress_every", "threshold", "threshold_grid"}
        changed = {key for key in config if config[key] != saved["config"][key]} - adjustable
        if changed or config["stop_steps"] <= saved["step"] or saved["device_type"] != args.device.type:
            parser.error(f"Resume requires the same training settings and device type, and a later stop. Changed: {sorted(changed)}")
    return config


def main():
    parser, args = parse_args()
    state_path = args.checkpoint or args.resume
    saved = torch.load(state_path, map_location="cpu", weights_only=True) if state_path else None
    config = resolve_config(parser, args, saved)
    if args.print_config:
        return
    if args.device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this session")
    if args.device.type == "cuda" and config["precision"] == "bf16" and not args.eval_only:
        with torch.cuda.device(args.device):
            if not torch.cuda.is_bf16_supported():
                parser.error("The GPU does not support BF16")
    set_seed(config["seed"])
    paper = PAPER_BC5CDR
    model_config = {**config, "model_max_length": paper["model_max_length"]} if args.paper_bc5cdr else config
    model = build_model(load_pretrained_model(model_config, args.device), config).to(args.device)
    if saved:
        model.load_state_dict(saved["model"], strict=True)
        del saved["model"]
    select_trainable_parameters(model, config)
    named = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if not named and not args.eval_only:
        raise ValueError("The trainable-parameter hook selected no parameters")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f"continued_{config['run_name']}_", dir=args.output_dir)).resolve()
    print(f"Run directory: {run_dir}", flush=True)
    command = shlex.join([sys.executable, "-u", str(SCRIPT), *sys.argv[1:]])
    (run_dir / "rerun.sh").write_text(
        f"#!/usr/bin/env bash\nset -e\ncd {shlex.quote(str(Path.cwd()))}\n{command}\n", encoding="utf-8",
    )
    actual = {"config": config, "device": str(args.device), "optimizer": "AdamW", "schedule": "cosine_with_warmup",
              "checkpoint": str(state_path.resolve()) if state_path else f"{config['model']}@{config['model_revision']}",
              "checkpoint_step": saved["step"] if saved else 0, "eval_only": args.eval_only, "smoke": args.smoke,
              "evaluation_protocol": "paper_table2_bc5cdr" if args.paper_bc5cdr else (
                  "target_test" if args.benchmark_json else "source_validation"
              ),
              "effective_threshold": paper["threshold"] if args.paper_bc5cdr else config["threshold"],
              "source_rows_per_five_steps": {source: spec[-1] for source, spec in SOURCES.items()},
              "packages": {name: version(name) for name in ("torch", "transformers", "gliner")},
              "trainable": {name: param.numel() for name, param in named.items()},
              "focal_loss": {key: getattr(model.config, f"loss_{key}") for key in ("alpha", "gamma", "reduction")},
              "label_smoothing": model.config.label_smoothing}
    write_json(run_dir / "run_config.json", actual)

    if args.paper_bc5cdr or args.benchmark_json:
        model.eval()
        if args.paper_bc5cdr:
            rows, path = load_paper_bc5cdr()
            result = evaluate_rows(model, rows, paper["entity_types"], run_dir, "paper_table2_bc5cdr",
                                   [paper["threshold"]], config["progress_every"], protocol=paper)
            result.update(paper_protocol=paper, test_source=str(path))
            baseline_path = ROOT / "reproduction/bc5cdr/metrics.json"
            if baseline_path.is_file():
                result["reproduced_official_baseline"] = read_json(baseline_path)["micro_metrics"]
        else:
            rows = read_json(args.benchmark_json)
            omitted = {label for row in rows for _, _, label in row["ner"]} - set(args.entity_types)
            if omitted:
                raise ValueError(f"Target labels missing from --entity-types: {sorted(omitted)}")
            result = evaluate_rows(model, rows, args.entity_types, run_dir, "target_test",
                                   [config["threshold"]], config["progress_every"])
            result.update(test_source=str(args.benchmark_json.resolve()), entity_types=args.entity_types)
        write_json(run_dir / "metrics.json", result)
        return

    train, validation, manifest = load_sources(model, config)
    write_json(run_dir / "splits.json", manifest)
    if saved and data_identity(manifest) != saved["data"]:
        raise ValueError("The source split or label inventory differs from the checkpoint")
    if args.eval_only:
        evaluate_sources(model, validation, manifest, config, run_dir, args.sweep_thresholds)
        return
    batches = make_batches(config)
    write_json(run_dir / "batch_order.json", {
        "train_rows": [row["document_id"] for row in train], "schedule_microbatches": batches,
        "microbatches_per_optimizer_step": config["gradient_accumulation"],
        "start_step": saved["step"] if saved else 0,
        "stop_step": min(2, config["stop_steps"]) if args.smoke else config["stop_steps"],
    })
    fit(model, tuple(named.values()), train, validation, batches, manifest, config, args, run_dir, saved)


if __name__ == "__main__":
    main()
