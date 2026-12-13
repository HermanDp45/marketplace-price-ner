import argparse
import functools
import json
import os
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HOME", ".cache")

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer

from utils import (
    choose_prediction,
    dialogue_context,
    ensemble_candidates,
    find_target_spans,
    make_predictions,
    price_value,
    read_rows,
    score_predictions,
    write_answer,
)

LABELS = ("O", "B", "I")


class FeatureDataset(Dataset):
    def __init__(self, features):
        self.features = features

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index]


def build_features(rows, tokenizer, max_length=512, stride=128, training=False):
    features = []
    contexts = []
    skipped = 0
    for row_index, row in enumerate(rows):
        text, buyer_ranges = dialogue_context(row)
        contexts.append((text, buyer_ranges))
        target_spans = find_target_spans(row, buyer_ranges)
        if training and row.get("target", "NONE") != "NONE" and not target_spans:
            skipped += 1
            continue
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            stride=stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            add_special_tokens=True,
        )
        for input_ids, offsets in zip(encoded["input_ids"], encoded["offset_mapping"]):
            feature = {
                "input_ids": input_ids,
                "row_index": row_index,
                "offsets": offsets,
            }
            if training:
                labels = [-100] * len(input_ids)
                for token_index, (start, end) in enumerate(offsets):
                    if start == end:
                        continue
                    labels[token_index] = 0
                    for span_start, span_end in target_spans:
                        if start < span_end and end > span_start:
                            is_first = not any(
                                old_start < span_end and old_end > span_start
                                for old_start, old_end in offsets[:token_index]
                            )
                            labels[token_index] = 1 if is_first else 2
                            break
                feature["labels"] = labels
                feature.pop("offsets")
            features.append(feature)
    return features, contexts, skipped


def collate_features(features, pad_token_id, include_offsets=False):
    max_length = max(len(feature["input_ids"]) for feature in features)
    batch = {"input_ids": [], "attention_mask": []}
    if "labels" in features[0]:
        batch["labels"] = []
    if include_offsets:
        batch["offset_mapping"] = []
    for feature in features:
        padding = max_length - len(feature["input_ids"])
        batch["input_ids"].append(feature["input_ids"] + [pad_token_id] * padding)
        batch["attention_mask"].append([1] * len(feature["input_ids"]) + [0] * padding)
        if "labels" in feature:
            batch["labels"].append(feature["labels"] + [-100] * padding)
        if include_offsets:
            batch["offset_mapping"].append(feature["offsets"] + [(0, 0)] * padding)
    result = {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}
    return result, features


def _finish_entity(entity, text, buyer_ranges, output):
    if entity is None:
        return
    start, end, scores = entity
    if any(start >= buyer_start and end <= buyer_end for buyer_start, buyer_end in buyer_ranges):
        value = text[start:end]
        if value:
            output[(start, end)] = {
                "text": value,
                "score": sum(scores) / len(scores),
                "start": start,
                "end": end,
            }


def _entities(label_ids, probabilities, offsets, text, buyer_ranges):
    output = {}
    entity = None
    for label_id, offset, token_probabilities in zip(label_ids, offsets, probabilities):
        start, end = map(int, offset)
        if start == end:
            continue
        label_id = int(label_id)
        if label_id == 0:
            _finish_entity(entity, text, buyer_ranges, output)
            entity = None
            continue
        if label_id == 1 or entity is None or start > entity[1] + 2:
            _finish_entity(entity, text, buyer_ranges, output)
            entity = [start, end, [float(token_probabilities[label_id])]]
        else:
            entity[1] = end
            entity[2].append(float(token_probabilities[label_id]))
    _finish_entity(entity, text, buyer_ranges, output)
    return list(output.values())


@torch.inference_mode()
def predict_candidates(
    model,
    tokenizer,
    rows,
    batch_size=64,
    max_length=512,
    stride=128,
    device=None,
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    features, contexts, _ = build_features(rows, tokenizer, max_length, stride, training=False)
    loader = DataLoader(
        FeatureDataset(features),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=functools.partial(collate_features, pad_token_id=tokenizer.pad_token_id, include_offsets=True),
    )
    results = [[] for _ in rows]
    model.eval()
    for batch, original_features in loader:
        row_indices = [feature["row_index"] for feature in original_features]
        lengths = [len(feature["input_ids"]) for feature in original_features]
        offsets = batch.pop("offset_mapping")
        batch = {key: value.to(device) for key, value in batch.items()}
        logits = model(**batch).logits.float()
        probabilities = logits.softmax(dim=-1).cpu()
        predictions = probabilities.argmax(dim=-1)
        for index, row_index in enumerate(row_indices):
            text, buyer_ranges = contexts[row_index]
            length = lengths[index]
            entities = _entities(
                predictions[index, :length],
                probabilities[index, :length],
                offsets[index, :length],
                text,
                buyer_ranges,
            )
            existing = {(item["start"], item["end"]): item for item in results[row_index]}
            for entity in entities:
                key = (entity["start"], entity["end"])
                if key not in existing or entity["score"] > existing[key]["score"]:
                    existing[key] = entity
            results[row_index] = list(existing.values())
    for row, candidates in zip(rows, results):
        for candidate in candidates:
            candidate["value"] = price_value(candidate["text"], row["vertical"])
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--model-dir", nargs="+", default=["artifacts"])
    parser.add_argument("--postprocessing-config")
    parser.add_argument("--input", default="test.csv")
    parser.add_argument("--output", default="answer.csv")
    parser.add_argument("--candidates-output")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config_path = args.postprocessing_config or Path(args.model_dir[0], "run_config.json")
    with Path(config_path).open(encoding="utf-8") as f:
        config = json.load(f)
    rows = read_rows(Path(args.data_dir) / args.input)
    model_candidates = []
    for model_dir in args.model_dir:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
        model = AutoModelForTokenClassification.from_pretrained(model_dir).to(device)
        model_candidates.append(
            predict_candidates(
                model,
                tokenizer,
                rows,
                batch_size=args.batch_size,
                max_length=config.get("max_length", 512),
                stride=config.get("stride", 128),
                device=device,
            )
        )
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    candidates = ensemble_candidates(model_candidates) if len(model_candidates) > 1 else model_candidates[0]
    if args.candidates_output:
        Path(args.candidates_output).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.candidates_output).open("w", encoding="utf-8") as f:
            json.dump(candidates, f, ensure_ascii=False)
    predictions = make_predictions(
        rows,
        candidates,
        config.get("thresholds", {"default": 0.5}),
        config.get("strategies"),
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    write_answer(args.output, rows, predictions)
    print(f"saved {len(predictions)} rows to {args.output}")
    if "target" in rows[0]:
        print(json.dumps(score_predictions(rows, predictions), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
