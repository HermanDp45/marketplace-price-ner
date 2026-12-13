#!/usr/bin/env python3
"""Проверка синтетического JSONL перед обучением.

Ошибки (код возврата 1):
  - JSON не парсится, неверная схема, side не bool;
  - target не NONE и при этом не равен посимвольно подстроке реплики покупателя (side=false);
  - chat_id повторяется (в том числе между файлами);
  - длина диалога вне 1-8 сообщений;
  - --strict (по умолчанию): в файле не 50 строк или распределение не
    Services 30 / Realty 8 / Goods 6 / Transport 6, с ценой не 36, NONE не 14.

Предупреждения (не влияют на код возврата):
  - меньше 8 диалогов, где покупатель сам назвал и отверг большую цену и назвал меньшую
    (эвристика: цифра в реплике покупателя, рядом слова отказа, этой цифры не было раньше
    у продавца, и она больше target);
  - одинаковые длинные реплики в разных диалогах;
  - числа в репликах покупателя в NONE-диалогах — для проверки глазами.

Запуск: python3 -I validate_synthetic.py [--no-strict] file1.jsonl [file2.jsonl ...]
"""
import json
import re
import sys
from collections import Counter, defaultdict

VERTICALS = {"Goods", "Transport", "Realty", "Services"}
KEYS = ["chat_id", "vertical", "payload", "target"]
MIN_LEN, MAX_LEN = 1, 8
ROWS_PER_FILE = 50
VERTICAL_COUNT = {"Services": 30, "Realty": 8, "Goods": 6, "Transport": 6}
PRICED, NONE = 36, 14
MIN_SELF_REJECTED = 8
# слова, которые не должны попасть в target вместе с ценой
FORBIDDEN_START = ("за ", "до ", "не ", "больше ", "максимум", "по ", "в ")

UNIT_RE = r"(?:тыс\.?(?:руб\.?)?|тысяч[а-я]*|т\.?\s?р\.?|млн|миллион[а-я]*|лям[а-я]*|рубл[е-я]+|руб\.?|к|т|р)"
# число с необязательной единицей: 25.000, 5 600 000, 3,5 тыс, 520тыс, 310т.р., 1000р
PRICE_RE = re.compile(r"(?<![\w.])(\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?)\s?(" + UNIT_RE + r")?(?![а-я])", re.IGNORECASE)
# числа и числительные в тексте — чтобы глазами проверить NONE-диалоги
NUM_RE = re.compile(
    r"\d+[\d.,\-: ]*|\b(?:один|одна|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"полтора|полторы|сотен|сотни|тысяч\w*|миллион\w*)\b",
    re.IGNORECASE,
)
# слова отказа в одном предложении с ценой
REJECT_RE = re.compile(
    r"не\s+готов[а-я]*|не\s+потя\w*|не\s+буду|не\s+отд(?:ам|авать)|не\s+дам|не\s+плачу|не\s+беру|"
    r"не\s+куплю|не\s+брать|не\s+покупать|не\s+делать|не\s+подходит|дорог\w*|\bмного\b|перебор|"
    r"выше\s+(?:моего\s+|нашего\s+|наших\s+|моих\s+)?(?:бюджета|возможностей|средств|сил)|"
    r"отпадает|не\s+вариант|не\s+реально|нереально|не\s+осилю|не\s+вывезу|\bне\s+тяну\b|"
    r"не\s+могу|не\s+заплач\w*|пересчитал[а-я]*"
)
MULT = {
    "к": 1000, "т": 1000, "т.р": 1000, "т.р.": 1000, "тыс": 1000, "тыс.": 1000,
    "тыс.руб": 1000, "тыс.руб.": 1000, "млн": 1e6, "лям": 1e6, "ляма": 1e6, "лямы": 1e6,
    "лямов": 1e6, "р": 1, "р.": 1, "руб": 1, "руб.": 1,
}
MAG_WORDS = {
    "тысяча": 1000, "тысячи": 1000, "тысяч": 1000, "тысячу": 1000, "тыс": 1000,
    "сотня": 100, "сотни": 100, "сотен": 100,
    "миллион": 1e6, "миллиона": 1e6, "миллионов": 1e6, "млн": 1e6, "лям": 1e6, "ляма": 1e6,
}
NUM_WORDS = {}
for _w, _n in {
    "ноль": 0, "один": 1, "одна": 1, "одну": 1, "два": 2, "две": 2, "три": 3, "четыре": 4,
    "пять": 5, "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10,
    "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15,
    "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19, "двадцать": 20,
    "тридцать": 30, "сорок": 40, "пятьдесят": 50, "сто": 100, "двести": 200, "триста": 300,
    "четыреста": 400, "пятьсот": 500, "шестьсот": 600, "семьсот": 700, "восемьсот": 800,
    "девятьсот": 900, "полтора": 1.5, "полторы": 1.5, "полутора": 1.5,
    # родительный падеж: «до шести тысяч», «не дороже двухсот»
    "одного": 1, "двух": 2, "трех": 3, "четырех": 4, "пяти": 5, "шести": 6, "семи": 7,
    "восьми": 8, "девяти": 9, "десяти": 10, "одиннадцати": 11, "двенадцати": 12,
    "двадцати": 20, "тридцати": 30, "сорока": 40, "пятидесяти": 50, "ста": 100,
    "двухсот": 200, "трехсот": 300, "четырехсот": 400, "пятисот": 500, "шестисот": 600,
    "семисот": 700, "восьмисот": 800, "девятисот": 900,
}.items():
    NUM_WORDS[_w] = _n
for _w in ("миллиону", "миллионе", "тысяче", "тысячам", "тысячах", "сотнях", "сотням"):
    NUM_WORDS.setdefault(_w, None)  # заглушка, чтобы не считать такие target распознанными
MULT.update(MAG_WORDS)  # «800 тысяч», «2 миллиона», «5,5 тысяч»


def parse_digits(num):
    if " " in num or "\u00a0" in num:  # группы разрядов: 5 600 000
        head, *tail = num.replace("\u00a0", " ").split(" ")
        if not all(len(x) == 3 for x in tail):
            return None
        return int(num.replace(" ", "").replace("\u00a0", ""))
    if "," in num and "." in num:
        return float(num.replace(".", "").replace(",", "."))
    if "," in num:
        return float(num.replace(",", "."))
    if "." in num:  # 25.000 — разряды, 2.5 — дробь
        head, tail = num.split(".")
        return int(head + tail) if len(tail) == 3 else float(num)
    return int(num)


def to_value(text):
    """Числовое значение цены: '25.000' -> 25000, '3,5 тыс' -> 3500, 'две тысячи' -> 2000.
    None, если распознать не удалось."""
    t = text.strip().lower().replace("ё", "е").replace("\u00a0", " ")
    m = re.fullmatch(r"(\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?)\s?(" + UNIT_RE + r")?", t)
    if not m:  # разряд перед числом: «тысяч 5», «миллиона два»
        m_rev = re.fullmatch(r"(тысяч[а-я]*|миллион[а-я]*)\s+(\d+(?:[.,]\d+)?)", t)
        if m_rev and m_rev.group(1) in MAG_WORDS:
            value = parse_digits(m_rev.group(2))
            return None if value is None else value * MAG_WORDS[m_rev.group(1)]
        m = None
    if m:
        value = parse_digits(m.group(1))
        if value is None:
            return None
        return value * MULT.get((m.group(2) or "").replace(" ", ""), 1)
    total, value = 0, 0
    for w in re.findall(r"[а-я]+", t):
        if w == "половиной":
            total += 0.5
        elif w in ("с", "руб", "рублей", "рубля", "р"):
            continue
        elif w in MAG_WORDS:
            if total:  # число перед разрядом: «двести тысяч»
                value += total * MAG_WORDS[w]
                total = 0
            else:  # разряд перед числом: «тысячу двести», «миллион»
                value += MAG_WORDS[w]
        elif w in NUM_WORDS and NUM_WORDS[w] is not None:
            total += NUM_WORDS[w]
        else:
            return None
    return value + total if (value or total) else None


def numbers_in(text):
    """[(строка, значение, позиция)] для всех чисел с единицами в тексте."""
    out = []
    for m in PRICE_RE.finditer(text):
        out.append((m.group(0), to_value(m.group(0)), m.start()))
    return out


def self_named_rejected(obj):
    """Реплики, где покупатель сам назвал цену больше target и тут же от неё отказался."""
    if obj.get("target") == "NONE":
        return []
    target_value = to_value(obj.get("target", ""))
    if target_value is None:
        return []
    found, seller_values = [], set()
    for msg in obj.get("payload", []):
        if not isinstance(msg, dict):
            continue
        if msg.get("side") is True:
            for _, value, _ in numbers_in(msg.get("text", "")):
                if value is not None:
                    seller_values.add(value)
            continue
        text = msg.get("text", "")
        spans = []
        for sent in re.split(r"(?<=[.!?;])\s+|\n", text):
            if not REJECT_RE.search(sent):
                continue
            for raw, value, pos in numbers_in(sent):
                if value is not None and value > target_value and value not in seller_values:
                    spans.append(raw)
        if spans:
            found.append((text, spans))
    return found


def check_line(line):
    errors = []
    try:
        obj = json.loads(line)
    except json.JSONDecodeError as e:
        return None, [f"JSON не парсится: {e}"]

    if list(obj.keys()) != KEYS:
        errors.append(f"ключи {list(obj.keys())}, ожидается {KEYS}")

    chat_id = obj.get("chat_id")
    if not isinstance(chat_id, str) or not chat_id:
        errors.append("chat_id не строка")

    vertical = obj.get("vertical")
    if vertical not in VERTICALS:
        errors.append(f"vertical={vertical!r}")

    payload = obj.get("payload")
    buyer_texts = []
    if not isinstance(payload, list):
        errors.append("payload не список")
        payload = []
    elif not MIN_LEN <= len(payload) <= MAX_LEN:
        errors.append(f"в диалоге {len(payload)} сообщений, ожидается {MIN_LEN}-{MAX_LEN}")

    for i, msg in enumerate(payload):
        if not isinstance(msg, dict) or list(msg.keys()) != ["side", "text"]:
            bad = list(msg.keys()) if isinstance(msg, dict) else type(msg).__name__
            errors.append(f"сообщение {i}: ключи {bad}")
            continue
        if type(msg["side"]) is not bool:  # строки "true"/"false" не проходят
            errors.append(f"сообщение {i}: side={msg['side']!r}, нужен JSON-bool")
        if not isinstance(msg["text"], str) or not msg["text"].strip():
            errors.append(f"сообщение {i}: пустой текст")
        elif msg["side"] is False:
            buyer_texts.append(msg["text"])

    target = obj.get("target")
    if not isinstance(target, str):
        errors.append("target не строка")
    elif target != "NONE":
        if target != target.strip():
            errors.append(f"target {target!r}: крайние пробелы")
        # завершающий знак не входит в цену; точка допустима только как часть
        # сокращения-единицы: «тыс.», «т.р.», но не «2500.»
        words = re.findall(r"[A-Za-zА-Яа-я]+", target)
        is_unit_abbr = bool(words) and len(words[-1]) <= 3
        if target.endswith(("?", "!", ",", ";")) or (target.endswith(".") and not is_unit_abbr):
            errors.append(f"target {target!r}: завершающий знак")
        if target.lower().startswith(FORBIDDEN_START):
            errors.append(f"target {target!r}: лишнее слово в начале")
        if not target.strip():
            errors.append("target пустой")
        if not any(target in t for t in buyer_texts):
            errors.append(f"target {target!r} не является подстрокой реплики покупателя")
        if to_value(target) is None:
            errors.append(f"target {target!r}: не распознан как цена")

    return obj, errors


def load(paths):
    rows, errors, seen, by_file = [], [], {}, defaultdict(list)
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    errors.append(f"{path}:{lineno}: пустая строка")
                    continue
                obj, errs = check_line(line)
                errors.extend(f"{path}:{lineno}: {e}" for e in errs)
                if obj is None:
                    continue
                if obj.get("chat_id") in seen:
                    errors.append(f"{path}:{lineno}: повтор chat_id {obj.get('chat_id')!r} (уже есть в {seen[obj.get('chat_id')]})")
                seen[obj.get("chat_id")] = path
                rows.append(obj)
                by_file[path].append(obj)
    return rows, by_file, errors


def main(argv):
    strict = "--no-strict" not in argv
    paths = [a for a in argv if not a.startswith("--")]
    if not paths:
        sys.exit(__doc__)
    rows, by_file, errors = load(paths)

    print(f"строк: {len(rows)} в {len(paths)} файле(ах)")
    by_vert = Counter((r["vertical"], r["target"] == "NONE") for r in rows)
    print(f"{'vertical':10} {'цена':>5} {'NONE':>5} {'всего':>6}")
    for v in sorted(VERTICALS):
        price, none = by_vert[(v, False)], by_vert[(v, True)]
        print(f"{v:10} {price:>5} {none:>5} {price + none:>6}")
    total_price = sum(1 for r in rows if r["target"] != "NONE")
    print(f"{'итого':10} {total_price:>5} {len(rows) - total_price:>5} {len(rows):>6}")
    print("длина диалогов:", dict(sorted(Counter(len(r["payload"]) for r in rows).items())))

    if strict:
        for path, objs in by_file.items():
            vc = Counter(o["vertical"] for o in objs)
            priced = sum(1 for o in objs if o["target"] != "NONE")
            if len(objs) != ROWS_PER_FILE or any(vc.get(v, 0) != n for v, n in VERTICAL_COUNT.items()):
                errors.append(f"{path}: {len(objs)} строк, по вертикалям {dict(vc)}, ожидается {VERTICAL_COUNT}")
            if priced != PRICED or len(objs) - priced != NONE:
                errors.append(f"{path}: с ценой {priced}, NONE {len(objs) - priced}, ожидается {PRICED}/{NONE}")

    print("\n--- target по вертикалям ---")
    for v in sorted(VERTICALS):
        targets = [r["target"] for r in rows if r["vertical"] == v and r["target"] != "NONE"]
        print(f"{v} ({len(targets)}): {targets}")

    print("\n--- покупатель сам назвал и отверг большую цену (нужно >= 8 на файл) ---")
    for path, objs in by_file.items():
        hits = []
        for o in objs:
            for text, spans in self_named_rejected(o):
                hits.append((o["chat_id"], o["target"], spans, text))
        print(f"{path}: {len({h[0] for h in hits})} диалогов")
        for chat_id, target, spans, text in hits:
            print(f"  {chat_id}: target={target!r}, отвергнуто {spans} | {text}")
        if len({h[0] for h in hits}) < MIN_SELF_REJECTED:
            print(f"  ВНИМАНИЕ: меньше {MIN_SELF_REJECTED} таких диалогов")

    print("\n--- одинаковые реплики (от 25 символов) в разных диалогах ---")
    where = defaultdict(list)
    for r in rows:
        for m in r["payload"]:
            if isinstance(m, dict) and isinstance(m.get("text"), str) and len(m["text"]) >= 25:
                where[m["text"]].append(r["chat_id"])
    dupes = {t: ids for t, ids in where.items() if len(ids) > 1}
    if dupes:
        for t, ids in sorted(dupes.items(), key=lambda kv: -len(kv[1]))[:40]:
            print(f"  x{len(ids)} {ids[:5]}: {t}")
    else:
        print("  нет")

    print("\n--- числа в репликах покупателя в NONE-диалогах (проверить глазами) ---")
    for r in rows:
        if r["target"] != "NONE":
            continue
        for m in r["payload"]:
            if isinstance(m, dict) and m.get("side") is False:
                nums = [n.strip() for n in NUM_RE.findall(m.get("text", ""))]
                if nums:
                    print(f"{r['chat_id']}: {nums} | {m['text']}")

    if errors:
        print(f"\nОШИБОК: {len(errors)}")
        for e in errors:
            print(" -", e)
        return 1
    print("\nОшибок нет")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
