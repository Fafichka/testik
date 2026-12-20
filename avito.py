from __future__ import annotations

import argparse
import csv
import io
import json
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
from catboost import CatBoostClassifier

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"


MASK = re.compile(r"<[^<>\n]{1,60}>|\\u[0-9a-fA-F]{4}|https?://\S+")
NUMBER = r"\d+(?:[ \u00a0\u202f'’]\d{3}(?!\d)){0,2}(?:[.,'’]\d+){0,2}"
MILLION = r"(?:миллион|милион|мильон|лям|лимон)(?:а|ов)?|лямон|млн|мил|мл|кк|м"
THOUSAND = r"тысяч(?:а|и|у|е)?|тыс[ч]?|тыщ[аиу]?|тыр|тр|тис|тыш|тиш|тсч|[ткk]"
RUBLE = r"руб(?:лей|ля|ль)?|р|₽|\$|€|доллар(?:а|ов)?|евро|дирхам|рэ"
SMALL = dict(
    enumerate(
        [
            "ноль",
            "один",
            "два",
            "три",
            "четыре",
            "пять",
            "шесть",
            "семь",
            "восемь",
            "девять",
            "десять",
            "одиннадцать",
            "двенадцать",
            "тринадцать",
            "четырнадцать",
            "пятнадцать",
            "шестнадцать",
            "семнадцать",
            "восемнадцать",
            "девятнадцать",
        ]
    )
)
VALUES = {v: k for k, v in SMALL.items()}
VALUES.update(
    {
        w: 10 * i
        for i, w in enumerate(
            [
                "двадцать",
                "тридцать",
                "сорок",
                "пятьдесят",
                "шестьдесят",
                "семьдесят",
                "восемьдесят",
                "девяносто",
            ],
            2,
        )
    }
)
VALUES.update(
    {
        w: 100 * i
        for i, w in enumerate(
            [
                "сто",
                "двести",
                "триста",
                "четыреста",
                "пятьсот",
                "шестьсот",
                "семьсот",
                "восемьсот",
                "девятьсот",
            ],
            1,
        )
    }
)
VALUES.update(
    {
        "одна": 1,
        "одну": 1,
        "две": 2,
        "полтора": 1.5,
        "полторы": 1.5,
        "полмиллиона": 500000,
        "сотку": 100,
        "полтинник": 50,
        "трехсот": 300,
        "десятку": 10,
        "пятерку": 5,
        "единичку": 1,
    }
)
MILL = re.compile(rf"(?:{MILLION})(?![а-яёa-z])", re.IGNORECASE)
THOU = re.compile(rf"(?:{THOUSAND})(?![а-яёa-z])", re.IGNORECASE)
CASH = re.compile(r"руб|[₽$€]|р$|доллар|евро|дирхам", re.IGNORECASE)
SCALES = r"тысяч[аиу]?|тыщ[аиу]?|миллион(?:а|ов)?|мильон|милион|лям(?:а|ов|он)?|лимон"
WORD = "|".join(VALUES) + rf"|{SCALES}|трёхсот|пятёрку"
WORDS = rf"(?<!\w)(?:{WORD})\b(?:\s+(?:{WORD}|сотен|сотни)\b){{0,6}}"
UNIT = rf"(?:(?:{MILLION}|{THOUSAND})(?![а-яёa-z])(?:\.?\s*(?:{RUBLE})(?![а-яёa-z]))?|(?:{RUBLE}|лур|мр|ть)(?![а-яёa-z]))"
PRICE = re.compile(rf"(?P<base>{NUMBER}|{WORDS})(?:[ \u00a0\u202f]*(?P<unit>{UNIT}))?", re.IGNORECASE)
RANGE = re.compile(r"\s*(?:[-–—…]+|до|или)\s*", re.IGNORECASE)
PER_MONTH = re.compile(r"(?:/мес|\+\s*ку)\b", re.IGNORECASE)


@dataclass
class Amount:
    msg: int
    start: int
    end: int
    text: str
    base: str
    unit: str
    value: float
    low: bool = False
    high: bool = False
    blocked: bool = False
    direct: bool = False
    threshold: float = 0.4


def numeric(base, unit):
    if base[0].isdigit():
        pieces = re.split("[.,'’]", re.sub(r"\s", "", base))
        if len(pieces) == 2 and (len(pieces[1]) < 3 or MILL.match(unit)):
            n = float(".".join(pieces))
        else:
            n = float("".join(pieces))
    else:
        n = total = 0
        for word in base.lower().replace("ё", "е").split():
            if word in VALUES:
                n += VALUES[word]
            elif word in ("сотен", "сотни"):
                n = (n or 1) * 100
            elif MILL.match(word) or THOU.match(word):
                total += (n or 1) * (1_000_000 if MILL.match(word) else 1000)
                n = 0
        n += total
    if MILL.match(unit):
        return n * 1_000_000
    if THOU.match(unit):
        return n * 1000
    return n


def extract(text, i=0):
    clean = MASK.sub(lambda m: "#" * len(m[0]), text)
    found = []
    for m in PRICE.finditer(clean):
        a, b = m.span()
        base, unit = m["base"], m["unit"] or ""
        if re.fullmatch(r"(?:т|м|млн)\.\s*(?:р|руб)", unit, re.IGNORECASE) and clean[b : b + 1] == ".":
            b += 1
        tail = PER_MONTH.match(clean, b)
        if tail:
            b = tail.end()
        item = Amount(i, a, b, text[a:b], base, unit, numeric(base, unit))
        if found and re.fullmatch(r"[ \xa0]*", clean[found[-1].end : a]) and base.isdigit():
            prev = found[-1]
            if (MILL.fullmatch(prev.unit) or MILL.fullmatch(prev.base)) and len(base) <= 3:
                found.pop()
                value = prev.value + (item.value if THOU.match(unit) else item.value * 1000)
                item = Amount(
                    i, prev.start, b, text[prev.start : b], prev.base, prev.unit or prev.base, value
                )
            elif prev.base.lower() in ("тысяч", "тыщ") and not prev.unit:
                found.pop()
                item = Amount(i, prev.start, b, text[prev.start : b], base, prev.base, item.value * 1000)
        if found and RANGE.fullmatch(clean[found[-1].end : a]):
            found[-1].low = item.high = True
            if item.unit and not found[-1].unit:
                found[-1].value = numeric(found[-1].base, item.unit)
        found.append(item)
    return found


SIGNALS = [
    r"\bза\b",
    r"\bдо\b",
    r"\bпо\b",
    r"\bна\b",
    r"\bот\b",
    r"\b(в|к|с)\b",
    r"бюдж|бюжд|бюдет|бюдш",
    r"цен|стоим|стоит|стоят|сумм|ден[ье]|деньг|прайс",
    r"заб[еи]р|забра|куп[ил]|покуп|приобр|возьм|взя[лт]|выкуп|сним|снять|аренд",
    r"отда|отд[оа]|отпуст|прода|уступ|сдад|сдат|скин|подвин|подел|отправи|сдела",
    r"готов|смогу|могу|могли|можете|можно|возмож|получится|смож|реально|предл[оа]|дава[йи]",
    r"договор|по рукам|устро|интересн|рассмотр|рассматр|обсуд|согла|пойдет|пойдёт|подума|надума|вариант|торг",
    r"макс|кра[йя]|потолок|предел|придел|хотя бы|хотел|рассчит|расчит|рассчет|расчет|улож|ориентир|располага|готов|выше|больше|не более|есть только",
    r"на рук|налич|налик|налом|сегодня|сразу|завтра|прие[хд]|подъе[хд]|быстр|срочн",
    r"скидк|сниж|сбро|сбив|скин|сбрасы|уступ|дешевле|минус|вычет|сбав",
    r"обмен|меняю|доплат|добав|разниц|поменя|меняет|бартер",
    r"доставк|пересыл|перевоз|комисси|аванс|задат|залог|предопл|ремонт|влож",
    r"дорог|много|дешев|мало|спасибо|благодар|наш[её]л|видел|покупал|предлагают|други[хем]|объявлен|указан|написан",
    r"\b(час|минут|год|лет|мес|дн|день|сут|врем|завтра|вечер|утра|сегодня|ноч|недел|январ|феврал|марта|апрел|мая|июн|июл|август|сентябр|октябр|ноябр|декабр|числ|раз[аы]?\b)",
    r"\b(шт|чел|метр|сотк|кил|комнат|квадрат|куб|этаж|размер|штук|дет|детей|ребен|взросл|площад|км|кг)",
]
SIGNALS = [re.compile(s) for s in SIGNALS]
NON_PRICE = re.compile(
    r"^\s*[-.,]?\s*(?:%|:|\d|[а-яa-z]{1,2}\d|"
    r"(?:шт|чел|см|мм|м2|м²|кв|км|кг|кб|гб|сек|мин|л|ч|г|д|х|x|го|й|я|ой|ая|ого)\b|"
    r"(?:час|год|лет|соток|куб|квадрат|единиц|пачек|месяц|дн|день|человек|взросл|реб[её]н|дет|минут|размер|ноч|недел|сут|метр|комнат|числ|пассажир|мест|тонн|кило|январ|феврал|марта|апрел|мая|июн|июл|август|сентябр|октябр|ноябр|декабр|штук))"
)
ASK = re.compile(
    r"бюдж|сколько|поч[её]м|какую|какая|цен|сумм|стоим|рассчит|хотит|предл[ао]|устро|ваш вариант|за какую|скок"
)
REPLY = re.compile(
    r"\bнет\b|не[та]т|не (?:интерес|отда|устро|соглас|получ|готов|уступ|могу|смож|прода|пойд)|мало|дешев|низк|смешно|извин|вряд|спасибо|к сожалению|отказ|миним|крайн|последн|торг"
)
GREET = re.compile(
    r"здрав\w*|добры[йе]|добро[ге]|доброе|день|дня|утро|вечер\w*|ноч[ьи]|доброго|привет\w*|салам|алейкум|добр\w*|подскажите|пожалуйста"
)
TOKEN = re.compile(r"[а-яёa-z]+|\d+")


def context(s):
    return MASK.sub(" ", s.lower()).replace("ё", "е").strip()


INTENT = re.compile(
    r"заб[еи]р|забра|куп[ил]|пр[ие]обр|возьм|взя[лт]|отда(?!м\b)|прода[дште]|"
    r"договор|предл[оа](?:жу|гаю|гаем|жить|жение)|по рукам|уступ[и]|устроит|"
    r"рассмотр|рассматр|сдад|снять|арендов|сним[уе]|отпуст|надума|поедет|сдела[еий]|обсужд"
)
LIMIT = re.compile(
    r"бюдж|макс|край|потолок|на рук|всего есть|налич|налик|улож|расс?чит|пр[еи]дел|"
    r"хотел|выше|больше|не более|не дороже|денег|располага|могу дать|готов|позволить|"
    r"отдал бы|предлож|собрал|мне бы|у (?:меня|нас)|я думал|думал[аи]? в|цену вижу|"
    r"хочу|примерно|в районе|в наличии|ближе к|не выше|по цене|склоняюсь"
)
NEGATIVE = re.compile(
    r"не готов|не возьму|не буду|не куплю|не потян|не устраив|дороговато|очень дорого|"
    r"доплат|добавлю|к доплате|скидк[аиу] (?:на|в)|скин[ье]т?е? (?!до)|минус|"
    r"доставк[аиу] (?:за|стоит)|за доставку|стоимость доставк|проезд|пересылк|"
    r"обмен|бартер|вложить|на ремонт|покупал|указано|в объявлении|в магазин|продавал"
)
SELL_ASK = re.compile(
    r"бюдж|сколько (?:вы |бы )?(?:хот|дад|нуж|готов|предл|край)|по цене|ваш[аиу]? (?:цен|предл)|на какую|цену хотел|сколько за|какая (?:сумм|цен)|какую (?:сумм|цен)|крайняя|расс?чит|минимальн|устроит|за сколько"
)
TIME = re.compile(
    r"(?:\b(?:в|с|после|к|до|на|около|часов|после|время|числа|размер|лет|мне|год|рост|пробег|площадь))\s*$"
)
MULTIPLY = re.compile(r"[\d.,]\s*[*хx×/:]\s*$|^\s*[*хx×/:]\s*\d")

EXTRA_LEFT = re.compile(
    r"(?:доплат\w*|добавлю|скидк\w*|скин[ье]те|сбросите|уступите|"
    r"за доставку|за пересылку|доставк[ауи]|пересылк[ауи]|за ремонт|"
    r"залог|предоплата|аванс|стоимость доставки|доставку готов отдать)"
    r"(?:\s+(?:на|в|еще|рублей|составит|стоит|будет|примерно|в размере))?\W*$"
)
EXTRA_RIGHT = re.compile(
    r"^\W*(?:скинете|сбросите|скидк|доплат|добавлю|за доставку|на доставку|"
    r"не готов|не возьму|не потяну|не куплю|не буду брать|мне дорого|очень дорого)"
)
PROMISE = re.compile(
    r"\b(?:дам|даю|могу дать|предлагаю|предложу|могу предложить|готов предложить|"
    r"давайте|максимум|потолок|бюджет|расс?читыва\w*|цена для меня|"
    r"готов заплатить|готова заплатить|готов отдать|хотелось бы|хочу|цену вижу)"
    r"(?:\s+(?:только|до|по|в|на|за|около|примерно|в районе|не более|в пределах|вам)){0,3}\W*$"
)


def mark_intent(x, left, right):
    year = bool(
        re.fullmatch(r"(?:19|20)\d{2}", x.base)
        and not x.unit
        and (
            re.search(r"(?:конца|начал[ао]|год[ау]?|выпуск)\s*$", left)
            or re.match(r"^\s*г(?:од\w*)?\b", right)
        )
    )
    x.blocked = bool(EXTRA_LEFT.search(left) or EXTRA_RIGHT.search(right) or year)
    if not x.blocked and (x.unit or x.value >= 2) and not NON_PRICE.match(right):
        x.direct = bool(
            PROMISE.search(left)
            or (re.search(r"\bза\s*$", left) and INTENT.search(left[-35:] + " " + right[:35]))
            or re.match(
                r"^\W*(?:заберу|куплю|отдадите|готов[аы]? забрать|предлагаю|дам\b|могу дать|предложу|возьму|и по рукам)",
                right,
            )
        )


def features(vertical, texts, sides, amounts):
    norm = [context(t) for t in texts]
    frequencies = Counter(x.text for x in amounts)
    per_message = Counter(x.msg for x in amounts)
    exchange = bool(
        re.search(
            r"рассрочк|доплат|обмен|бартер|меняете|поменя", " ".join(n for n, s in zip(norm, sides) if not s)
        )
    )
    best = max((x.value for x in amounts), default=0)
    for j, x in enumerate(amounts):
        i = x.msg
        left = context(texts[i][: x.start])
        right = context(texts[i][x.end :])
        near_l, near_r = left[-55:], right[:55]
        before = norm[i - 1][-160:] if i else ""
        after = norm[i + 1][:160] if i + 1 < len(texts) else ""
        seller_q = next((norm[k][-160:] for k in range(i - 1, -1, -1) if sides[k]), "")
        seller_a = next((norm[k][:160] for k in range(i + 1, len(texts)) if sides[k]), "")
        prev = " ".join(norm[k] for k in range(max(0, i - 2), i) if not sides[k])[-120:]
        cont = " ".join(norm[k] for k in range(i + 1, min(i + 3, len(texts))) if not sides[k])[:120]
        digits = re.sub(r"\D", "", x.base)
        price = x.text.lower()
        number = int(digits[:14] or 0)
        clean_l = GREET.sub(" ", left)
        words_l = TOKEN.findall(left)
        words_r = TOKEN.findall(right)
        last = words_l[-1] if words_l else ""
        nxt = words_r[0] if words_r else ""
        local = near_l + " @ " + near_r
        tight = left[-25:] + " @ " + right[:25]
        strong = bool(INTENT.search(local) or LIMIT.search(local))
        only = not TOKEN.search(clean_l + right)
        mark_intent(x, left, right)
        x.threshold = cutoff(x, near_l, near_r, vertical)
        near_words_l = " ".join(words_l[-2:])
        near_words_r = " ".join(words_r[:2])
        local_f = [
            *(vertical == v for v in VERTICALS),
            len(x.text),
            len(digits),
            len(digits) - len(digits.rstrip("0")),
            number,
            number % 5 == 0,
            number % 10 == 0,
            number < 25,
            1950 <= number <= 2035,
            digits.startswith("0"),
            not digits,
            "." in x.base,
            "," in x.base,
            " " in x.base,
            "\xa0" in x.text,
            bool(x.unit),
            bool(CASH.search(price)),
            bool(MILL.search(price)),
            bool(THOU.search(price)),
            x.unit.lower() == "м",
            "₽" in price,
            x.value,
            x.low,
            x.high,
            bool(INTENT.search(local)),
            bool(LIMIT.search(local)),
            bool(INTENT.search(tight)),
            bool(LIMIT.search(tight)),
            bool(NEGATIVE.search(local)),
            bool(NEGATIVE.search(tight)),
            bool(SELL_ASK.search(seller_q)),
            bool(SELL_ASK.search(before)),
            bool(TIME.search(left)),
            bool(MULTIPLY.search(left[-10:])),
            bool(MULTIPLY.search(right[:10])),
            bool(re.search(r"\bза\s*$", left)),
            bool(re.search(r"\bза\b", local)) and strong,
            bool(x.unit) and strong,
            only and bool(SELL_ASK.search(seller_q)),
            bool(
                re.search(
                    r"\b(за|до|по|предложить|максимум|бюджет|готов|есть|предлагаю|давайте|цена|край)\W*$",
                    left,
                )
            ),
            bool(re.search(r"дорог|передум|надум|перезвон|пишит|не обид|если вдруг|дороже", cont)),
            bool(re.search(r"сколько|цен|торг|дорог|дешев|уступ|договор|бюдж|хотел", prev)),
            bool(
                re.search(
                    r"даром|шут|дешев|дорог|мало|низк|обиж|берит|давайте|интересн|предлож|скин|забир|обсуди|соглас|устро|отдам|уступ|обид|торг|продам|рассмотр|предлаг|куплю",
                    seller_a,
                )
            ),
            x.blocked,
            x.direct,
            bool(re.search(r"бюдж|улож|расс?чит|на рук|потолок|могу дать|максимум", local)),
            bool(
                re.search(
                    r"предложили|раньше|уже|дорого|дешево|не готов|написан|покупал|предлагают|продавал", local
                )
            ),
            last in {"на", "по", "за", "от", "до"} and bool(x.unit),
            bool(re.search(r"[а-яёa-z]$", left)) and not left.endswith("за"),
            bool(
                re.search(r"после|окошк|запис|во сколько|завтра|сегодня|когда|время|удобно|времен", seller_q)
            ),
            bool(
                re.search(
                    r"размер|площад|ширин|высот|длин|диаметр|квадрат|вес|метр|объем|количеств|штук", seller_q
                )
            ),
            bool(
                re.search(r"бюдж|цена|сумма|сколько|край|предлож|хотите", " ".join(norm[max(0, i - 4) : i]))
            ),
        ]
        global_f = [
            exchange,
            x.value == best,
            len(amounts),
            j,
            len(amounts) - j - 1,
            frequencies[x.text],
            per_message[i],
            j > 0 and x.value > amounts[j - 1].value,
            j + 1 < len(amounts) and x.value < amounts[j + 1].value,
            len(texts),
            i,
            len(texts) - i - 1,
            i > 0 and sides[i - 1],
            i + 1 < len(texts) and sides[i + 1],
        ]
        local_f += [
            len(left),
            len(right),
            len(words_l),
            len(words_r),
            len(TOKEN.findall(clean_l)),
            not TOKEN.search(clean_l + right),
            "?" in right,
            right.startswith("?"),
            "?" in left,
            "!" in right,
            left.endswith(":"),
            right.startswith(":"),
            left.endswith(("-", "–")),
            right.startswith(("-", "–")),
            bool(NON_PRICE.match(right)),
            bool(re.search(r"\d", left)),
            bool(re.search(r"\d", right)),
            bool(re.match(r"[a-zа-яё]", texts[i][x.end :], re.IGNORECASE)),
            bool(re.search(r"[a-zа-яё]$", texts[i][: x.start], re.IGNORECASE)),
            last in {"за", "по"},
            last == "до",
            last in {"на", "от", "с", "к", "в"},
            nxt in {"за", "и", "с", "по"},
            nxt in {"можно", "заберу", "отдадите", "готов"},
            bool(ASK.search(seller_q)),
            bool(REPLY.search(seller_a)),
            bool(ASK.search(before)),
            bool(REPLY.search(after)),
            bool(re.search(r"\d", seller_q)),
            bool(re.search(r"\d", seller_a)),
            bool(re.search(r"\d", before)),
            bool(re.search(r"\d", after)),
            len(before),
            len(after),
            price in seller_q,
            price in seller_a,
            x.base.lower() in seller_q,
            x.base.lower() in seller_a,
            "бюдж" in seller_q,
            "бюдж" in prev,
            "бюдж" in cont,
            "бюдж" in left[-24:],
            "бюдж" in right[:16],
        ]
        for pattern in SIGNALS:
            local_f.extend(
                (
                    bool(pattern.search(near_l)),
                    bool(pattern.search(near_r)),
                    bool(pattern.search(near_words_l)),
                    bool(pattern.search(near_words_r)),
                    bool(pattern.search(prev)),
                    bool(pattern.search(cont)),
                )
            )
        yield local_f, global_f


@dataclass
class Dataset:
    local: np.ndarray
    extra: np.ndarray
    labels: np.ndarray
    ids: np.ndarray
    amounts: list[Amount]

    def groups(self):
        for row, indices in groupby(range(len(self.ids)), key=self.ids.__getitem__):
            yield row, list(indices)


def prepare(rows):
    local, extra, y, owners, prices = [], [], [], [], []
    for row_id, row in enumerate(rows):
        msgs = json.loads(row["payload"])
        texts = [m["text"] for m in msgs]
        sides = [m["side"] for m in msgs]
        amounts = [a for i, t in enumerate(texts) if sides[i] is False for a in extract(t, i)]
        if not amounts:
            continue
        for a, (f, g) in zip(amounts, features(row["vertical"], texts, sides, amounts)):
            local.append(f)
            extra.append(g)
            owners.append(row_id)
            prices.append(a)
            y.append(int(a.text == row.get("target")))
    return Dataset(
        np.asarray(local, dtype=np.float32),
        np.asarray(extra, dtype=np.float32),
        np.asarray(y),
        np.asarray(owners),
        prices,
    )


def classifier(seed, steps):
    return CatBoostClassifier(
        iterations=steps,
        learning_rate=0.09 if steps <= 300 else 0.075,
        depth=6,
        l2_leaf_reg=2,
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=6,
    )


def first_level(data, other):
    folds = data.ids % 4
    oof = np.zeros(len(data.labels))
    predictions = [np.zeros(len(d.ids)) for d in other]
    for fold in range(4):
        print(f"  Часть {fold + 1} из 4", flush=True)
        mask = folds == fold
        model = classifier(42 + fold, 300)
        model.fit(data.local[~mask], data.labels[~mask])
        oof[mask] = model.predict_proba(data.local[mask])[:, 1]
        for prob, d in zip(predictions, other):
            if len(d.ids):
                prob += model.predict_proba(d.local)[:, 1] / 4
    return [oof] + predictions


def relative(data, p):
    result = []
    items = data.amounts
    for _, group in data.groups():
        for k in group:
            alt = [i for i in group if items[i].text != items[k].text]
            before = max((p[i] for i in alt if i < k), default=0)
            after = max((p[i] for i in alt if i > k), default=0)
            competitor = max(before, after)
            v = items[k].value
            v2 = items[max(alt, key=p.__getitem__)].value if alt else 0
            ratio = v / max(v2, 1e-10)
            scaled = ratio / 1000 if ratio > 100 else ratio * 1000 if ratio < 0.01 else ratio
            result.append(
                [
                    p[k],
                    before,
                    after,
                    competitor,
                    p[k] - competitor,
                    p[k] >= competitor,
                    scaled,
                    scaled > 1,
                    ratio,
                    v2,
                    before > after,
                    max((p[i] for i in alt if items[i].value > v), default=0),
                    max((p[i] for i in alt if items[i].value < v), default=0),
                ]
            )
    return np.column_stack((data.local, data.extra, result))


def second_level(train, others, probs):
    model = classifier(42, 500)
    model.fit(relative(train, probs[0]), train.labels)
    return [model.predict_proba(relative(d, p))[:, 1] if len(d.ids) else p for d, p in zip(others, probs[1:])]


EXCLUDE = re.compile(
    r"не выйдет (?:на|за) @|\bдоплат\w*(?:\s+максимум)?\s+@|"
    r"доставк[ауи]\s+(?:по \w+\s+)?(?:до|не более|от|около)\s*@|"
    r"@\s*(?:новый|новые|новая|пробег)\b|\bпробег\s*(?:до|максимум|около)?\s*@|"
    r"\b(?:доставк[ауи]|доплат\w*|пересылк[ауи])(?:\s+(?:за|еще|будет|стоит|не более|около|готов отдать|готов заплатить))?\s*@|"
    r"\b(?:скину|скинуть|скинем|скиньте|скидка|скидку|скидки|доставка|доставку|пересылка|доплата|доплату)\s*(?:в|на|будет|размером|в размере)?\s*@|"
    r"@\s*(?:рублей )?(?:скидка|скинете|сбросите|на доставку|доплаты|доплатить|агентск)|"
    r"\b(?:было|была|продавал[иа]?|продан[аоы]?|покупал[иа]?|заплатил[аи]?|платил[иа]?)\s*(?:за )?@|"
    r"@\s*(?:это )?за (?:какую|что|м2|кв|доставку|пересылку)|"
    r"\b(?:спасибо|благодарю) за @|@\s*(?:в рассрочку)|"
    r"@\s*(?:дорого|дороговато|не готов|не тяну|не устраивает)|"
    r"(?:не куплю|не готов|не возьму|не хочу брать) за @"
)
STRONG = re.compile(
    r"\b(?:могу предложить|дам|даю|могу дать|предлагаю|куплю|заберу|я бы хотел|"
    r"у меня|у нас|в наличии|расс?читыва\w*|ближе к|наличн\w*|бюджет|не более|не больше|максимум|"
    r"цена для меня|по цене планирую|цену вижу)\s*(?:на|до|за|в)?\s*@|"
    r"@\s*(?:предлагаю|даю|готов[аы]? (?:купить|забрать)|могу дать|отда[шд]|"
    r"заберу|куплю|договоримся|уложи|на рук|есть на рук|и по рукам)|"
    r"(?:в|за) @ (?:уложи|готов|договор|можно|купить)|"
    r"^(?:здравствуйте[.,!]*\s+)?за @\s*[?!]*$"
)


def cutoff(x, left, right, vertical):
    s = (left + " @ " + right).strip()
    if re.match(r"^[.!?]+\s*за (?:доставку|пересылку)", right) and re.search(
        r"(?:готов[аы]? (?:отдать|заплатить)|дам|предлагаю|заберу за)$", left
    ):
        return 0.15
    if x.blocked or EXCLUDE.search(s) or re.search(r"доплач[уи]\w*\s*$", left):
        return float("inf")
    if not x.unit and re.search(r"\d{1,2}:\d\d", left):
        return 0.40
    if not x.unit and x.value < 5 and not x.base[0].isdigit():
        return 0.40
    if not NON_PRICE.match(right) and not NEGATIVE.search(s):
        limit = x.high and re.search(r"\b(?:за|до|бюджет)\b|торг", left)
        from_others = re.search(r"мне (?:цену )?(?:назвал|называют|насчитали|оценили|предложили)", left)
        money_range = x.high and x.unit and x.unit.lower() != "м" and x.value >= 100 and not from_others
        if (x.unit or x.value >= 2) and (STRONG.search(s) or limit or money_range):
            return 0.15
        if (
            vertical == "Services"
            and re.search(r"\bза\s*$", left)
            and x.value >= 100
            and not re.search(
                r"\b(?:нашел|мне предложили|продал|продают|уже|берут|покупал|платил|делала|что входит)\b", s
            )
        ):
            return 0.15
    return 0.30 if x.direct else 0.40


def select(data, local, joint, n_rows):
    probability = (local + joint) / 2
    answers = [NONE] * n_rows
    for row_id, group in data.groups():
        offers = []
        for j in group:
            item = data.amounts[j]
            if item.low or probability[j] < item.threshold:
                continue
            if item.high and j > 0:
                prev = data.amounts[j - 1]
                if prev.unit.lower() == item.unit.lower() and prev.value > item.value and not prev.blocked:
                    item = prev
            offers.append((probability[j], item))
        if not offers:
            continue

        best_p, best = max(offers, key=lambda pair: pair[0])
        reliable = [
            (p, x)
            for p, x in offers
            if (p >= 0.85 * best_p or (x.direct and p >= 0.35))
            and (
                best.value <= x.value <= best.value * 2
                or (x.direct and best.direct and best.value < x.value <= best.value * 100)
            )
        ]
        _, winner = max(reliable, key=lambda pair: (pair[1].value, pair[0]))
        answers[row_id] = winner.text
    return answers


def score(rows, pred, verbose=True):
    scores = []
    for v in VERTICALS:
        pairs = [(r["target"], p) for r, p in zip(rows, pred) if r["vertical"] == v]
        P = sum(p != NONE for t, p in pairs)
        T = sum(t != NONE for t, p in pairs)
        C = sum(t == p and t != NONE for t, p in pairs)
        f1 = 2 * C / (P + T) if P + T else 0
        scores.append(f1)
        if verbose:
            print(f"{v:10}  P={P:4}  T={T:4}  C={C:4}  F1={f1:.5f}")
    if verbose:
        print(f"Macro-F1 = {np.mean(scores):.5f}")
    return scores


FILES = ("train.csv", "val.csv", "test.csv")
URL = "https://stepik.org/media/attachments/lesson/2756239/" + quote("Данные_для_кандидатов.zip")


def load_data(source=None):
    if source is None:
        if all(Path(name).is_file() for name in FILES):
            source = Path(".")
        elif Path("Данные_для_кандидатов.zip").is_file():
            source = Path("Данные_для_кандидатов.zip")
        else:
            print("Загружаю архив с данными Stepik…", flush=True)
            try:
                with urlopen(URL, timeout=60) as response:
                    source = io.BytesIO(response.read())
            except OSError as err:
                raise SystemExit("Не удалось скачать данные. Укажите путь к архиву или папке с CSV.") from err
    if isinstance(source, (Path, str)):
        source = Path(source)
        if source.is_dir():
            parts = []
            for name in FILES:
                with (source / name).open(encoding="utf-8-sig", newline="") as stream:
                    parts.append(list(csv.DictReader(stream)))
            return parts
    parts = []
    with zipfile.ZipFile(source) as archive:
        for name in FILES:
            with archive.open(name) as raw, io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as stream:
                parts.append(list(csv.DictReader(stream)))
    return parts


def write_answer(path, rows, prices):
    ids = [r["chat_id"] for r in rows]
    if len(set(ids)) != len(ids) or not all(ids):
        raise ValueError("В тесте есть пустые или повторяющиеся chat_id")
    if len(prices) != len(ids) or any(not p.strip() for p in prices):
        raise ValueError("Для каждого диалога нужна одна непустая строка ответа")
    for row, price in zip(rows, prices):
        if price == NONE:
            continue
        if not any(m["side"] is False and price in m["text"] for m in json.loads(row["payload"])):
            raise ValueError(f"Фрагмент отсутствует в репликах покупателя {row['chat_id']}")

    header = ["chat_id", "target_price"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(zip(ids, prices))
    with path.open(encoding="utf-8", newline="") as stream:
        check = csv.reader(stream)
        if next(check) != header or list(check) != [[i, p] for i, p in zip(ids, prices)]:
            raise ValueError("Содержимое CSV изменилось при записи")
    print(f"Готово! {path.resolve()} — {len(ids)} строк, с ценой {len(ids) - prices.count(NONE)}.")


def solve(source=None, output="answer.csv"):
    train, val, test = load_data(source)
    print(f"Диалогов для обучения {len(train)}, проверки {len(val)}, теста {len(test)}.")
    print("Ищу суммы и строю признаки…", flush=True)
    data = prepare(train)
    other = [prepare(val), prepare(test)]
    print("Обучаю модели для оценки каждой суммы…", flush=True)
    probs = first_level(data, other)
    print("Обучаю модель для сравнения сумм в диалоге…", flush=True)
    joint = second_level(data, other, probs)
    validation = select(other[0], probs[1], joint[0], len(val))
    baseline = select(other[0], probs[1], probs[1], len(val))
    print("Только первый этап")
    score(val, baseline)
    print("Оба этапа")
    score(val, validation)
    result = select(other[1], probs[2], joint[1], len(test))
    write_answer(Path(output), test, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Извлечение цен из диалогов Авито")
    parser.add_argument("source", nargs="?", type=Path, help="Папка с CSV или ZIP с данными")
    parser.add_argument("-o", "--output", type=Path, default=Path("answer.csv"), help="Путь к ответу")
    args = parser.parse_args()
    solve(args.source, args.output)
