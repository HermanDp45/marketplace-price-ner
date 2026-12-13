import argparse
import functools
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HOME", ".cache")

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

from solution import LABELS, FeatureDataset, build_features, collate_features, predict_candidates
from utils import crossfit_predictions, make_predictions, read_jsonl_rows, read_rows, score_predictions, tune_postprocessing, write_answer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--extra-data", nargs="*", default=[])
    parser.add_argument("--include-val", action="store_true")
    parser.add_argument("--postprocessing-config")
    parser.add_argument("--model", default="DeepPavlov/rubert-base-cased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_rows = read_rows(Path(args.data_dir) / "train.csv")
    val_rows = read_rows(Path(args.data_dir) / "val.csv")
    for extra_path in args.extra_data:
        extra_rows = read_jsonl_rows(extra_path)
        train_rows.extend(extra_rows)
        print(f"extra data: {extra_path}, rows={len(extra_rows)}", flush=True)
    postprocessing = {}
    if args.include_val:
        train_rows.extend(val_rows)
        print(f"training on train+val: {len(train_rows)} rows", flush=True)
        if not args.postprocessing_config:
            raise ValueError("--postprocessing-config is required with --include-val")
        with Path(args.postprocessing_config).open(encoding="utf-8") as f:
            postprocessing = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model,
        num_labels=len(LABELS),
        id2label={index: label for index, label in enumerate(LABELS)},
        label2id={label: index for index, label in enumerate(LABELS)},
    ).to(device)

    print("tokenizing train", flush=True)
    train_features, _, skipped = build_features(
        train_rows, tokenizer, args.max_length, args.stride, training=True
    )
    print(f"train windows: {len(train_features)}, skipped rows: {skipped}", flush=True)
    loader = DataLoader(
        FeatureDataset(train_features),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=functools.partial(collate_features, pad_token_id=tokenizer.pad_token_id),
        num_workers=0,
        pin_memory=device == "cuda",
    )

    decay_parameters = []
    other_parameters = []
    for name, parameter in model.named_parameters():
        if parameter.ndim > 1 and "LayerNorm" not in name:
            decay_parameters.append(parameter)
        else:
            other_parameters.append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_parameters, "weight_decay": args.weight_decay},
            {"params": other_parameters, "weight_decay": 0.0},
        ],
        lr=args.learning_rate,
    )
    steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(steps * args.warmup_ratio),
        num_training_steps=steps,
    )

    best_score = -1.0
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.time()
        running_loss = 0.0
        for batch_index, (batch, _) in enumerate(loader, 1):
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()
            global_step += 1
            if batch_index % 50 == 0 or batch_index == len(loader):
                print(
                    f"epoch={epoch} step={batch_index}/{len(loader)} "
                    f"loss={running_loss / batch_index:.4f} elapsed={(time.time() - started) / 60:.1f}m",
                    flush=True,
                )

        if args.include_val:
            continue

        candidates = predict_candidates(
            model,
            tokenizer,
            val_rows,
            batch_size=args.eval_batch_size,
            max_length=args.max_length,
            stride=args.stride,
            device=device,
        )
        crossfit = crossfit_predictions(val_rows, candidates, seed=args.seed)
        crossfit_scores = score_predictions(val_rows, crossfit)
        thresholds, strategies = tune_postprocessing(val_rows, candidates)
        predictions = make_predictions(val_rows, candidates, thresholds, strategies)
        scores = score_predictions(val_rows, predictions)
        fixed = make_predictions(val_rows, candidates, {vertical: 0.5 for vertical in scores if vertical != "macro_f1"})
        scores["crossfit_macro_f1"] = crossfit_scores["macro_f1"]
        scores["fixed_macro_f1"] = score_predictions(val_rows, fixed)["macro_f1"]
        print(f"epoch={epoch} thresholds={thresholds} strategies={strategies}", flush=True)
        print(json.dumps(scores, ensure_ascii=False, indent=2), flush=True)
        if crossfit_scores["macro_f1"] > best_score:
            best_score = crossfit_scores["macro_f1"]
            model.save_pretrained(output_dir, safe_serialization=True)
            tokenizer.save_pretrained(output_dir)
            config = vars(args).copy()
            config.update({
                "thresholds": thresholds,
                "strategies": strategies,
                "best_macro_f1": scores["macro_f1"],
                "best_crossfit_f1": best_score,
            })
            with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
                json.dump(config, f, ensure_ascii=False, indent=2)
            write_answer(output_dir / "val_answer.csv", val_rows, predictions)
            with (output_dir / "val_scores.json").open("w", encoding="utf-8") as f:
                json.dump(scores, f, ensure_ascii=False, indent=2)
            print(f"saved best crossfit={best_score:.5f} full={scores['macro_f1']:.5f}", flush=True)

    if args.include_val:
        model.save_pretrained(output_dir, safe_serialization=True)
        tokenizer.save_pretrained(output_dir)
        config = vars(args).copy()
        config.update({
            "thresholds": postprocessing["thresholds"],
            "strategies": postprocessing["strategies"],
        })
        with (output_dir / "run_config.json").open("w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        print(f"saved final model trained on {len(train_rows)} rows", flush=True)
    else:
        print(f"done best_crossfit_f1={best_score:.5f}", flush=True)


if __name__ == "__main__":
    main()
