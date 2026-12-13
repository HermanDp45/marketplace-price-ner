import csv
import json
import math
import random
import re
from pathlib import Path

VERTICALS = ("Goods", "Transport", "Realty", "Services")


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["messages"] = json.loads(row["payload"])
    return rows


def read_jsonl_rows(path):
    rows = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                row["messages"] = row["payload"]
                rows.append(row)
    return rows


def write_answer(path, rows, predictions):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        for row, prediction in zip(rows, predictions):
            writer.writerow([row["chat_id"], prediction or "NONE"])


def dialogue_context(row):
    parts = []
    buyer_ranges = []
    cursor = 0
    for message in row["messages"]:
        buyer = not message["side"]
        prefix = "Покупатель: " if buyer else "Продавец: "
        text = message.get("text") or ""
        if buyer:
            buyer_ranges.append((cursor + len(prefix), cursor + len(prefix) + len(text)))
        part = prefix + text + "\n"
        parts.append(part)
        cursor += len(part)
    return "".join(parts), buyer_ranges


def find_target_spans(row, buyer_ranges):
    target = row.get("target", "NONE")
    if not target or target == "NONE":
        return []
    spans = []
    text, _ = dialogue_context(row)
    for buyer_start, buyer_end in buyer_ranges:
        message = text[buyer_start:buyer_end]
        start = message.find(target)
        while start >= 0:
            spans.append((buyer_start + start, buyer_start + start + len(target)))
            start = message.find(target, start + len(target))
    return spans


_NUMBER_WORDS = {
    "ноль": 0,
    "один": 1,
    "одна": 1,
    "одно": 1,
    "два": 2,
    "две": 2,
    "двух": 2,
    "три": 3,
    "трех": 3,
    "четыре": 4,
    "четырех": 4,
    "пять": 5,
    "пяти": 5,
    "шесть": 6,
    "шести": 6,
    "семь": 7,
    "семи": 7,
    "восемь": 8,
    "восьми": 8,
    "девять": 9,
    "девяти": 9,
    "десять": 10,
    "десяти": 10,
    "одиннадцать": 11,
    "двенадцать": 12,
    "тринадцать": 13,
    "четырнадцать": 14,
    "пятнадцать": 15,
    "шестнадцать": 16,
    "семнадцать": 17,
    "восемнадцать": 18,
    "девятнадцать": 19,
    "двадцать": 20,
    "тридцать": 30,
    "сорок": 40,
    "пятьдесят": 50,
    "шестьдесят": 60,
    "семьдесят": 70,
    "восемьдесят": 80,
    "девяносто": 90,
    "сто": 100,
    "двести": 200,
    "триста": 300,
    "четыреста": 400,
    "пятьсот": 500,
    "шестьсот": 600,
    "семьсот": 700,
    "восемьсот": 800,
    "девятьсот": 900,
}


def _word_number(text):
    words = re.findall(r"[а-я]+", text)
    if not words or any(word not in _NUMBER_WORDS and word not in {
        "тысяча", "тысячи", "тысяч", "тыщ", "тыс", "миллион", "миллиона",
        "миллионов", "млн", "лям", "лимон", "сотен", "сотни", "сотня", "сотку",
    } for word in words):
        return None
    total = 0
    current = 0
    used = False
    for word in words:
        if word in _NUMBER_WORDS:
            current += _NUMBER_WORDS[word]
            used = True
        elif word in {"сотен", "сотни", "сотня", "сотку"}:
            current = max(current, 1) * 100
            used = True
        elif word in {"тысяча", "тысячи", "тысяч", "тыщ", "тыс"}:
            total += max(current, 1) * 1_000
            current = 0
            used = True
        elif word in {"миллион", "миллиона", "миллионов", "млн", "лям", "лимон"}:
            total += max(current, 1) * 1_000_000
            current = 0
            used = True
    return total + current if used else None


def price_value(text, vertical):
    normalized = text.casefold().replace("ё", "е").replace("\u00a0", " ").replace("\u202f", " ")
    match = re.search(r"\d+(?:[ .]\d{3})*(?:[.,]\d+)?|\d+(?:[.,]\d+)?", normalized)
    explicit_unit = False
    if match:
        raw = match.group()
        if re.fullmatch(r"\d{1,3}(?:[ .]\d{3})+", raw):
            raw = re.sub(r"[ .]", "", raw)
        else:
            raw = raw.replace(" ", "")
        value = float(raw.replace(",", "."))
        suffix = normalized[match.end():]
        if re.search(r"млн|мл\.?\s*р|миллион|лям|лимон", suffix):
            value *= 1_000_000
            explicit_unit = True
        elif re.search(r"тыс|тыщ|т\.?\s*р|(?:^|[^а-яa-z])к(?:[^а-яa-z]|$)|\bk\b", suffix):
            value *= 1_000
            explicit_unit = True
        elif re.search(r"сотен|сотни|сотня|сотку", suffix):
            value *= 100
            explicit_unit = True
        elif re.search(r"₽|руб|(?:^|[^а-яa-z])р\.?(?:[^а-яa-z]|$)", suffix):
            explicit_unit = True
    else:
        value = _word_number(normalized)
        if value is None:
            return None
        explicit_unit = bool(re.search(r"тыс|тыщ|миллион|млн|лям|лимон|сотен|сотни|сотня|сотку", normalized))
        value = float(value)
    if not explicit_unit:
        if vertical in {"Transport", "Realty"} and value <= 10:
            value *= 1_000_000
        elif vertical in {"Transport", "Realty"} or value <= 100:
            value *= 1_000
    return value if math.isfinite(value) else None


_UNIT_PATTERN = r"(?:тыс\w*|тыщ\w*|т\.?\s*р\.?|тр|млн|миллион\w*|лям\w*|лимон\w*|к|р\.?|руб\w*)"
_PRICE_AT_START = re.compile(
    r"\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?(?:\s*" + _UNIT_PATTERN + r")?",
    re.IGNORECASE,
)
_REJECTION_AFTER_PRICE = re.compile(
    r"^[\s,;.!?)—–-]*(?:не\s+(?:готов|готова|готовы|устраивает|могу|можем|интересно|подходит)"
    r"|мне\s+не\s+(?:подходит|интересно))",
    re.IGNORECASE,
)


def prepare_candidates(row, candidates, expand=False, reject=True):
    text, _ = dialogue_context(row)
    prepared = []
    for candidate in candidates:
        if reject and _REJECTION_AFTER_PRICE.match(text[candidate["end"]:candidate["end"] + 45]):
            continue
        candidate = candidate.copy()
        if expand and re.fullmatch(r"[\d., ]+", candidate["text"]):
            match = _PRICE_AT_START.match(text, candidate["start"])
            if match and len(match.group()) > len(candidate["text"]):
                candidate["text"] = match.group()
                candidate["end"] = candidate["start"] + len(candidate["text"])
                candidate["value"] = price_value(candidate["text"], row["vertical"])
        prepared.append(candidate)
    return prepared


def choose_prediction(candidates, vertical, threshold=0.0, mode="value"):
    by_text = {}
    for candidate in candidates:
        if candidate["score"] < threshold:
            continue
        old = by_text.get(candidate["text"])
        if old is None or candidate["score"] > old["score"]:
            by_text[candidate["text"]] = candidate
    if not by_text:
        return "NONE"
    candidates = list(by_text.values())
    for candidate in candidates:
        if "value" not in candidate:
            candidate["value"] = price_value(candidate["text"], vertical)
    if mode == "last":
        key = lambda c: (c["start"], c["score"])
    elif mode == "score":
        key = lambda c: c["score"]
    else:
        key = lambda c: (c["value"] is not None, c["value"] or 0.0, c["score"])
    return max(candidates, key=key)["text"]


def score_predictions(rows, predictions):
    stats = {vertical: [0, 0, 0] for vertical in VERTICALS}
    for row, prediction in zip(rows, predictions):
        target = row["target"]
        vertical = row["vertical"]
        if prediction != "NONE":
            stats[vertical][0] += 1
        if target != "NONE":
            stats[vertical][1] += 1
        if prediction != "NONE" and prediction == target:
            stats[vertical][2] += 1
    result = {}
    for vertical, (p, t, c) in stats.items():
        result[vertical] = {"f1": 2 * c / (p + t) if p + t else 0.0, "P": p, "T": t, "C": c}
    result["macro_f1"] = sum(result[v]["f1"] for v in VERTICALS) / len(VERTICALS)
    return result


def make_predictions(rows, all_candidates, thresholds, strategies=None):
    strategies = strategies or {}
    predictions = []
    for row, candidates in zip(rows, all_candidates):
        vertical = row["vertical"]
        strategy = strategies.get(vertical, {})
        candidates = prepare_candidates(row, candidates, expand=strategy.get("expand", False))
        threshold = thresholds.get(vertical, thresholds.get("default", 0.0))
        predictions.append(
            choose_prediction(candidates, vertical, threshold, strategy.get("mode", "value"))
        )
    return predictions


def tune_postprocessing(rows, all_candidates):
    grid = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 1.01]
    thresholds = {"default": 0.5}
    strategies = {}
    for vertical in VERTICALS:
        indices = [i for i, row in enumerate(rows) if row["vertical"] == vertical]
        prepared = {
            expand: {
                i: prepare_candidates(rows[i], all_candidates[i], expand=expand)
                for i in indices
            }
            for expand in (False, True)
        }
        best = (-1.0, 0.0, "value", False)
        for mode in ("value", "last"):
            for expand in (False, True):
                for threshold in grid:
                    p = t = c = 0
                    for i in indices:
                        prediction = choose_prediction(
                            prepared[expand][i], vertical, threshold, mode
                        )
                        target = rows[i]["target"]
                        p += prediction != "NONE"
                        t += target != "NONE"
                        c += prediction != "NONE" and prediction == target
                    f1 = 2 * c / (p + t) if p + t else 0.0
                    if f1 > best[0]:
                        best = (f1, threshold, mode, expand)
        _, thresholds[vertical], mode, expand = best
        strategies[vertical] = {"mode": mode, "expand": expand}
    return thresholds, strategies


def ensemble_candidates(model_candidates, weights=None):
    weights = weights or [1.0] * len(model_candidates)
    total_weight = sum(weights)
    rows = len(model_candidates[0])
    ensemble = []
    for row_index in range(rows):
        spans = {}
        for candidates, weight in zip(model_candidates, weights):
            for candidate in candidates[row_index]:
                key = (candidate["start"], candidate["end"])
                if key not in spans:
                    spans[key] = candidate.copy()
                    spans[key]["score"] = 0.0
                spans[key]["score"] += weight * candidate["score"] / total_weight
        ensemble.append(list(spans.values()))
    return ensemble


def crossfit_predictions(rows, all_candidates, folds=2, seed=42):
    rng = random.Random(seed)
    assignments = [0] * len(rows)
    groups = {}
    for index, row in enumerate(rows):
        key = (row["vertical"], row["target"] == "NONE")
        groups.setdefault(key, []).append(index)
    for indices in groups.values():
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            assignments[index] = position % folds
    predictions = ["NONE"] * len(rows)
    for fold in range(folds):
        tune_indices = [i for i in range(len(rows)) if assignments[i] != fold]
        eval_indices = [i for i in range(len(rows)) if assignments[i] == fold]
        thresholds, strategies = tune_postprocessing(
            [rows[i] for i in tune_indices],
            [all_candidates[i] for i in tune_indices],
        )
        fold_predictions = make_predictions(
            [rows[i] for i in eval_indices],
            [all_candidates[i] for i in eval_indices],
            thresholds,
            strategies,
        )
        for index, prediction in zip(eval_indices, fold_predictions):
            predictions[index] = prediction
    return predictions
