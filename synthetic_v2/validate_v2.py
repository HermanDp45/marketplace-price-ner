#!/usr/bin/env python3
"""Проверка synthetic_v2 + сравнение его распределения с train.

Запуск (из любой папки):
  python3 -I synthetic_v2/validate_v2.py synthetic_v2/synthetic_v2.jsonl --train Данные_для_кандидатов/train.csv
          [--v1 synthetic_v1/synthetic_v1.jsonl] [--val Данные_для_кандидатов/val.csv] [--test Данные_для_кандидатов/test.csv]

Без --train проверяется только сама синтетика. val/test читаются исключительно для проверки
«ни одно сообщение не совпадает дословно» — на печать ничего из них не выводится.
Код возврата: 1, если есть ошибки; предупреждения не меняют код возврата.
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NUM = re.compile(r"\d+(?:[.,]\d+)*")
PLACEHOLDER = re.compile(r"<[A-Z_]+-#\d+>")
# «продавец назвал цену» в своих репликах до реплики покупателя с target
SELLER_PRICE = re.compile(r"₽|руб|\d\s*(?:тыс|т\.?\s*р|тр\b|к\b|к\.)|(?<![\w.]>)р\b", re.I)
MEDIA = {"<IMAGE>", "<VIDEO>", "<VOICE>"}


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def messages(row):
    # у синтетики сообщения лежат в payload (список словарей), у train.csv — в разобранном messages
    payload = row.get("payload")
    return payload if isinstance(payload, list) else row["messages"]


def buyer(msgs):
    return [m.get("text") or "" for m in msgs if not m["side"]]


def seller(msgs):
    return [m.get("text") or "" for m in msgs if m["side"]]


def spans(target, msgs):
    found = []
    for text in buyer(msgs):
        start = text.find(target)
        while start >= 0:
            found.append((text, start))
            start = text.find(target, start + len(target))
    return found


def clean_occurrence(text, start, end):
    before = text[start - 1] if start else ""
    after = text[end:end + 2]
    glued = before.isdigit() or after[:1].isdigit() or re.match(r"[.,]\d", after) or re.search(r"\d[.,]$", text[:start])
    inside = any(p.start() < end and start < p.end() for p in PLACEHOLDER.finditer(text))
    return not glued and not inside


def validate(rows, errors, warnings):
    seen = set()
    for line_index, row in enumerate(rows, 1):
        rid = row.get("chat_id", f"строка {line_index}")
        if set(row) != {"chat_id", "vertical", "payload", "target"}:
            errors.append(f"{rid}: набор полей {sorted(row)}")
        if not isinstance(rid, str) or not re.fullmatch(r"synthetic_\d+", rid):
            errors.append(f"{rid}: неверный chat_id")
        if rid in seen:
            errors.append(f"{rid}: повторяющийся chat_id")
        seen.add(rid)
        if row.get("vertical") not in VERTICALS:
            errors.append(f"{rid}: неверная вертикаль {row.get('vertical')!r}")
        msgs = row.get("payload")
        if not isinstance(msgs, list) or len(msgs) < 2:
            errors.append(f"{rid}: payload должен быть списком из 2+ сообщений")
            continue
        for message in msgs:
            if not isinstance(message, dict) or set(message) != {"side", "text"} or not isinstance(message["side"], bool):
                errors.append(f"{rid}: сообщение без side/text")
            elif not isinstance(message["text"], str) or not message["text"].strip():
                errors.append(f"{rid}: пустой текст сообщения")
        if errors and errors[-1].startswith(rid):
            continue
        target = row.get("target")
        if target != "NONE":
            found = spans(target, msgs)
            if not found:
                errors.append(f"{rid}: target не найден в репликах покупателя")
            for text, start in found:
                if not clean_occurrence(text, start, start + len(target)):
                    errors.append(f"{rid}: target прилегает к другой цифре или внутри плейсхолдера")
            if any(target in text for text in seller(msgs)):
                warnings.append(f"{rid}: строка target встречается и у продавца")
        if len(msgs) >= 2 and msgs[0]["side"]:
            warnings.append(f"{rid}: диалог начинает продавец")
    texts = Counter()
    for row in rows:
        for text in {m["text"].strip() for m in row["payload"] if len(m["text"].strip()) >= 25 and m["text"].strip() not in MEDIA}:
            texts[text] += 1
    repeated = [(text, count) for text, count in texts.items() if count > 1]
    for text, count in sorted(repeated, key=lambda item: -item[1]):
        warnings.append(f"одно сообщение в {count} диалогах: {text[:60]!r}")


def leakage(rows, real_rows, name):
    """Сколько сообщений синтетики дословно (25+ символов, без учёта регистра и пробелов) совпадает с реальными."""
    real = set()
    for source in real_rows:
        msgs = json.loads(source["payload"]) if "payload" in source else source["payload"]
        for message in msgs:
            text = re.sub(r"\s+", " ", (message.get("text") or "")).strip()
            if len(text) >= 25 and text not in MEDIA and not PLACEHOLDER.fullmatch(text):
                real.add(text.casefold())
    hits = 0
    for row in rows:
        for message in row["payload"]:
            text = re.sub(r"\s+", " ", message["text"]).strip()
            if len(text) >= 25 and text not in MEDIA and text.casefold() in real:
                hits += 1
    return hits


def stats(rows, vertical):
    result = Counter()
    subset = [row for row in rows if row["vertical"] == vertical]
    result["rows"] = len(subset)
    if not subset:
        return result
    priced = [row for row in subset if row["target"] != "NONE"]
    none = [row for row in subset if row["target"] == "NONE"]
    for row in subset:
        msgs = messages(row)
        length = len(msgs)
        result["len2-5"] += length <= 5
        result["len6-11"] += 6 <= length <= 11
        result["len12+"] += length >= 12
        result["buyer_last"] += not msgs[-1]["side"]
        result["media"] += any(m["text"].strip() in {"<IMAGE>", "<VIDEO>"} for m in msgs)
        result["dup"] += any(a["side"] == b["side"] and a["text"] == b["text"] and len(a["text"]) > 3 for a, b in zip(msgs, msgs[1:]))
        result["brief"] += any("составлена по" in text for text in buyer(msgs))
        result["numbers_all"] += sum(len(NUM.findall(t)) for t in buyer(msgs))
    for row in priced:
        msgs = messages(row)
        found = spans(row["target"], msgs)
        if not found:  # в train ~0.5% priced-строк: target не находится у покупателя, при обучении пропускаются
            result["unfound"] += 1
            continue
        first_index = next(i for i, m in enumerate(msgs) if not m["side"] and row["target"] in m["text"])
        last_buyer = [i for i, m in enumerate(msgs) if not m["side"]][-1]
        result["in_first"] += first_index == next(i for i, m in enumerate(msgs) if not m["side"])
        result["in_last"] += not any(not m["side"] and row["target"] in m["text"] for m in msgs[last_buyer + 1:]) and any(
            not m["side"] and row["target"] in m["text"] for m in msgs[last_buyer:])
        result["after_seller_price"] += any(SELLER_PRICE.search(t) for t in seller(msgs[:first_index]))
        result["budget_first"] += not any(True for m in msgs[:first_index] if m["side"])
        result["numbers"] += sum(len(NUM.findall(t)) for t in buyer(msgs))
        result["spans"] += len(found)
        target = row["target"]
        result["fmt_digits"] += bool(re.fullmatch(r"[\d\s.,]+", target))
        result["fmt_words"] += not NUM.search(target)
    result["priced"] = len(priced)
    result["none_digits"] = sum(1 for row in none if any(NUM.search(t) for t in buyer(messages(row))))
    return result


def pct(part, whole):
    return f"{100 * part / whole:3.0f}%" if whole else "  — "


def table(label, rows):
    print(f"\n=== {label}: {len(rows)} строк")
    print("вертикаль   priced      длина 2-5 / 6-11 / 12+  buyer-last  медиа  дубль  анкета  чисел/цену  NONE с цифрами")
    print("  (чисел/цену — сколько цифр в репликах покупателя приходится на одну размеченную цену, по всем строкам вертикали)")
    result = {}
    for vertical in VERTICALS:
        s = stats(rows, vertical)
        result[vertical] = s
        if not s["rows"]:
            continue
        print(f"{vertical:10}  {s['priced']:4} ({pct(s['priced'], s['rows'])})   "
              f"{pct(s['len2-5'], s['rows'])} /{pct(s['len6-11'], s['rows'])} /{pct(s['len12+'], s['rows'])}   "
              f"{pct(s['buyer_last'], s['rows'])}      {pct(s['media'], s['rows'])}  {pct(s['dup'], s['rows'])}   "
              f"{pct(s['brief'], s['rows'])}    {s['numbers_all'] / max(s['spans'], 1):5.1f}      {pct(s['none_digits'], s['rows'] - s['priced'])}")
    print("по priced: доля target в 1-м сообщ. покупателя / в последнем сообщ. покупателя; сценарий (бюджет сразу / после цены продавца);"
          " формат (цифры / с юнитом / словами)")
    for vertical in VERTICALS:
        s = result[vertical]
        if not s["priced"]:
            continue
        unit = s["priced"] - s["fmt_digits"] - s["fmt_words"]
        print(f"{vertical:10}  {pct(s['in_first'], s['priced'])} / {pct(s['in_last'], s['priced'])};   "
              f"{pct(s['budget_first'], s['priced'])} / {pct(s['after_seller_price'], s['priced'])};   "
              f"{pct(s['fmt_digits'], s['priced'])} / {pct(unit, s['priced'])} / {pct(s['fmt_words'], s['priced'])}")
    return result


def mix(train_stats, new_stats, label):
    print(f"\n=== Доза: что происходит с train при добавлении {label} (без взвешивания, как в --extra-data)")
    for vertical in VERTICALS:
        base, add = train_stats[vertical], new_stats[vertical]
        if not base["rows"] or not add["rows"]:
            continue
        before = 100 * base["priced"] / base["rows"]
        after = 100 * (base["priced"] + add["priced"]) / (base["rows"] + add["rows"])
        share = 100 * add["rows"] / base["rows"]
        numbers_before = base["numbers_all"] / max(base["spans"], 1)
        numbers_after = (base["numbers_all"] + add["numbers_all"]) / max(base["spans"] + add["spans"], 1)
        print(f"{vertical:10} добавка {add['rows']:3} строк = {share:4.1f}% от train; priced в смеси {before:5.1f}% -> {after:5.1f}%;  "
              f"чисел на 1 цену {numbers_before:5.1f} -> {numbers_after:5.1f};  в priced-диалогах добавки других чисел на диалог: "
              f"{add['numbers'] / max(add['spans'], 1):4.1f} (train {base['numbers'] / max(base['spans'], 1):4.1f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("synthetic")
    parser.add_argument("--train")
    parser.add_argument("--val", nargs="*")
    parser.add_argument("--test", nargs="*")
    parser.add_argument("--v1")
    args = parser.parse_args()
    rows = load_jsonl(args.synthetic)
    errors, warnings = [], []
    validate(rows, errors, warnings)
    if args.v1:
        old = {row["chat_id"] for row in load_jsonl(args.v1)}
        errors += [f"chat_id пересекается с v1: {row['chat_id']}" for row in rows if row["chat_id"] in old]
    train_rows, train_stats = [], {}
    if args.train:
        train_rows = [dict(r, messages=json.loads(r["payload"])) for r in load_csv(args.train)]
        train_stats = table("train (только счётчики)", train_rows)
        hits = leakage(rows, train_rows, "train")
        (errors if hits else warnings).append(f"дословных совпадений сообщений (25+ символов) с train: {hits}")
    for name, paths in (("val", args.val), ("test", args.test)):
        for path in paths or []:
            hits = leakage(rows, load_csv(path), name)
            errors.append(f"дословных совпадений сообщений (25+ символов) с {name}: {hits}" if hits else "")
    errors[:] = [text for text in errors if text]
    new_stats = table("synthetic_v2", rows)
    if train_stats:
        mix(train_stats, new_stats, "synthetic_v2")
        if args.v1:
            mix(train_stats, table("synthetic v1", load_jsonl(args.v1)), "synthetic v1")
    print()
    for text in errors:
        print("ОШИБКА  ", text)
    for text in warnings:
        print("Внимание", text)
    print(f"\nстрок: {len(rows)}, ошибок: {len(errors)}, предупреждений: {len(warnings)}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
