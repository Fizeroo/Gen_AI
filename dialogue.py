"""Novice hiking dialogue: persistent slot state, quick clarifications and grounded plans.

Contract
--------
respond(text, state=None) -> dict with keys:
    answer      str   message to show the user
    status      str   "clarify" | "plan" | "ok" | "no_answer" | "unsupported" | "error"
    sources     list  [{"title", "url", "excerpt"}] (same shape as rag.ask_docs)
    plan        str   printable Markdown plan, or "" when this turn produced no plan
    state       dict  JSON-serialisable state; pass it back unchanged on the next turn
    topic       str | None  rag topic for direct questions; None for clarifications/plans
    confidence  float | None  trained topic classifier confidence for document questions

Clarifications and plans use slot rules and curated, attributed park evidence.
Direct document questions use the trained classifier and local LM Studio.
"""
from copy import deepcopy
from functools import lru_cache
import json
from datetime import date, timedelta
import re
from time import perf_counter

import rag
from classifier import classify

SLOTS = ("location", "duration", "when", "experience", "companions", "preferences")
REQUIRED = ("location", "duration", "when")
ALA_ARCHA = "Ала-Арча"
PAYMENT = re.compile(
    r"сом(?:ов|а)?\b|оплат|тариф|билет|стоимост|бесплатн|цен[аыу]|деньг|сколько стоит|"
    r"\bqr\b|price|\bfees?\b|ticket|\bcosts?\b|\bpay|budget|бюджет|дешев|\bдорого\b|"
    r"төлө|төлөм|акысы|баасы|канча\s+сом|бекер", re.IGNORECASE)


def _today():
    return date.today()


# ---------------------------------------------------------------- slot extraction
_NUM = {"один": 1, "одна": 1, "два": 2, "две": 2, "пару": 2, "пара": 2, "три": 3, "четыре": 4,
        "пять": 5, "шесть": 6, "one": 1, "a": 1, "two": 2, "couple of": 2, "a couple of": 2,
        "three": 3, "four": 4, "five": 5, "six": 6}
_NUM.update(бир=1, эки=2, үч=3, төрт=4, беш=5, алты=6)
_NUMBER = r"\b(\d+|" + "|".join(word for word in _NUM if word != "a") + ")"
_DURATION = [
    (re.compile(_NUMBER + r"[\s-]*саат", re.I), "h"),
    (re.compile(_NUMBER + r"[\s-]*күн", re.I), "d"),
    (re.compile(_NUMBER + r"[\s-]*(?:час(?:а|ов)?|ч\b|hours?|hrs?\b|h\b)", re.I), "h"),
    (re.compile(_NUMBER + r"[\s-]*(?:дн(?:я|ей)|день|сут(?:ки|ок)|days?\b)", re.I), "d"),
    (re.compile(r"пол[\s-]*дня|half[\s-]*(?:a[\s-]*)?day|жарым\s+күн", re.I), "half_day"),
    (re.compile(r"(?:на|один|целый|весь)\s+день|однодневн|day[\s-]*trip|full[\s-]*day|whole day", re.I), "1d"),
    (re.compile(r"с\s+ночёвк|с\s+ночевк|overnight|түнөп", re.I), "2d"),
    (re.compile(r"\b(?:толук|бүт)\s+күн", re.I), "1d"),
]
_MONTHS = [
    ("january", r"январ|january"), ("february", r"феврал|february"), ("march", r"\bмарт|march"),
    ("april", r"апрел|april"), ("may", r"\bма[йяе]\b|майск|\bмайда\b|\bin may\b|\bmay \d"), ("june", r"июн|june"),
    ("july", r"июл|july"), ("august", r"август|august"), ("september", r"сентябр|september"),
    ("october", r"октябр|october"), ("november", r"ноябр|november"), ("december", r"декабр|december"),
]
_SEASONS = [
    ("winter", r"\bзим(?:а|ой|у|ний|няя|нее)\b|winter"), ("spring", r"\bвесн(?:а|ой|у)\b|весенн|spring"),
    ("summer", r"\bлет(?:о|ом|ний|няя|нее)\b|summer"), ("autumn", r"\bосен(?:ь|ью)\b|осенн|autumn|in (?:the )?fall"),
]
_RELATIVE = [("today", r"сегодня|today"), ("tomorrow", r"завтра|tomorrow"),
             ("saturday", r"суббот|saturday|ишемби"), ("sunday", r"воскресень|sunday|жекшемби"),
             ("weekend", r"выходн|weekend"), ("next_week", r"следующей неделе|next week")]
_SEASONS += [("winter", r"\bкыш(?:ында)?\b"), ("spring", r"\bжаз(?:ында)?\b"),
             ("summer", r"\bжай(?:ында)?\b"), ("autumn", r"\bкүз(?:үндө)?\b")]
_RELATIVE += [("today", r"\bбүгүн\b"), ("tomorrow", r"\bэртең\b"),
              ("weekend", r"дем алыш"), ("next_week", r"келерки апта|кийинки апта")]
_SEASON_OF_MONTH = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                    6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
_MONTH_NUMBER = {name: n for n, (name, _) in enumerate(_MONTHS, 1)}
_EXPERIENCE = [
    ("some", r"бир аз тажрыйба|не новичок|not (?:a )?(?:beginner|novice)|немного опыт|небольшой опыт|"
             r"несколько раз|some experience|a few hikes|a little experience"),
    ("novice", r"новичок|новичк|впервые|первый раз|первый поход|без опыта|нет опыта|опыта нет|"
               r"никогда не ходил|биринчи жолу|тажрыйба\w* жок|башталгыч|beginner|novice|first[\s-]time|first hike|never hiked|no experience"),
    ("experienced", r"тажрыйбалуу|опытн|большой опыт|experienced|lots of experience"),
]
_COMPANIONS = [
    ("parents", r"ата-энем?\s+менен|родител|с мамой|с папой|parents|with my mother|with my father"),
    ("children", r"с детьми|с ребенком|с ребёнком|с сыном|с дочк|с дочерью|\bдетьми\b|\bдетей\b|"
                 r"\bреб[её]нка\b|балдар(?:ым)?\s+менен|\bkids?\b|children|my son|my daughter"),
    ("partner", r"с женой|с мужем|с девушкой|с парнем|вдвоём|вдвоем|with my (?:wife|husband|partner|girlfriend|boyfriend)"),
    ("friends", r"досум\s+менен|достор(?:ум)?\s+менен|с друз|с другом|с подруг|friends?\b"),
    ("group", r"топ\s+менен|группой|в группе|компанией|\bgroup\b"),
    ("dog", r"ит(?:им)?\s+менен|собак|\bdog\b"),
    ("solo", r"\bжалгыз\b|\bодин(?!\s+(?:день|час|раз))\b|\bодна\b|в одиночку|\bсама?\b|\balone\b|\bsolo\b|by myself|on my own"),
]
# Bare short replies are only meaningful as answers to the pending clarification.
_PENDING_REPLIES = {
    "experience": [("some", r"да|yes|есть|немного|a little|some|ооба|бар|бир аз"),
                   ("novice", r"нет|no|none|нету|никакого|жок"),
                   ("experienced", r"большой|много|a lot|lots|көп")],
    "companions": [("solo", r"нет|никто|no|nobody|no one|none|жок")],
    "when": [("unknown", r"не знаю|любое|неважно|don'?t know|any ?time|whenever|not sure|билбейм|али белгисиз")],
}
_DONT_KNOW = re.compile(r"\W*(?:не знаю|не уверен\w*|любое|неважно|нет|don'?t know|not sure|any|no|билбейм|жок)\W*", re.I)
_PREFERENCES = [
    ("waterfall", r"шаркыратма|водопад|waterfall"), ("glacier", r"мөңгү|ледник|glacier"), ("lake", r"\bкөл\w*|озер|озёр|lake"),
    ("cable_car", r"канатн|cable car|chairlift"), ("food", r"кафе|поесть|\bеда\b|\bfood\b|\bcafe\b|\beat\b"),
    ("quiet", r"без толп|тихо|спокойн|quiet|no crowds"), ("photo", r"фото|photo"),
    ("cost", PAYMENT.pattern),
]
_LOCATIONS = [
    (ALA_ARCHA, r"ала[\s-]?арч|ala[\s-]?arch|alaarch"),
    ("Ала-Куль", r"ала[\s-]?к[уө]л|ala[\s-]?kul"), ("Каракол", r"каракол|karakol"),
    ("Иссык-Куль", r"ысык[\s-]?көл|иссык|issyk"), ("Сон-Куль", r"соң[\s-]?көл|сон[\s-]?кул|son[\s-]?kul"),
    ("Сары-Челек", r"сары[\s-]?челек|sary[\s-]?chelek"), ("Джети-Огуз", r"джети|жети[\s-]?өгүз|jeti|djeti"),
    ("Алтын-Арашан", r"алтын[\s-]?араш|altyn[\s-]?arash"), ("Чон-Кемин", r"чо[нң][\s-]?кемин|chon[\s-]?kemin"),
    ("Кель-Суу", r"(?:кель|көл)[\s-]?суу|kel[\s-]?suu"),
]
_RESET = re.compile(r"^\s*(?:сброс|сбросить|начать заново|начнём заново|начнем заново|заново|reset|start over|кайра башта\w*|башынан башта\w*)\b", re.I)
_QUESTION = re.compile(
    r"\?|^\s*(?:сколько|можно ли|нужно ли|нужен ли|нужна ли|нужны ли|где|как|что|когда|какие|какой|какая|"
    r"есть ли|почему|how|what|where|can|do|does|is|are|should|when|which|why)\b|"
    r"\b(?:канча|кандай|кантип|качан|кайда|кайсы|эмне|болобу|керекпи|барбы|ачыкпы|жабыкпы|кабыл алабы)\b", re.I)
_PLAN = re.compile(
    r"план|поход|сходить|пойти|погулять|прогул|трек|хайк|собира|хочу в горы|plan|hik(?:e|ing)|trek|"
    r"itinerary|day out|go to|тоого чык|жөө жүр|кыдыр|баргым келет|барууну планда|барууга жардам|"
    r"саякат|сейил|планда|план түз", re.I)
_GREETING = re.compile(r"^\s*(?:привет|здравствуй\w*|добрый \w+|hi|hello|hey|салам|саламатсызбы|саламатсыздарбы)\W*$", re.I)


def _last(patterns, text):
    """Value of the pattern whose match ends last, so corrections like 'not 3 but 1 day' win."""
    best = None
    for value, pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            if re.search(r"\b(?:не|not)\s+(?:(?:в|на|on|in)\s+)?$", text[:match.start()], re.I):
                continue
            # Strictly later wins; on ties the earlier-listed (more specific) pattern is kept.
            if best is None or match.end() > best[0]:
                best = (match.end(), value, match)
    return best


def _duration(text):
    best = None
    for pattern, kind in _DURATION:
        for match in pattern.finditer(text):
            if best is None or match.end() >= best[0]:
                if kind in {"h", "d"}:
                    raw = match.group(1).casefold()
                    count = int(raw) if raw.isdigit() else _NUM.get(raw, 1)
                    if not 0 < count <= 30:
                        continue
                    value = f"{count}{kind}"
                else:
                    value = kind
                best = (match.end(), value)
    if best:
        return best[1]
    reversed_hours = re.search(r"час(?:а|ов)?\s+(?:на\s+)?" + _NUMBER, text, re.I)
    if reversed_hours:
        value = reversed_hours.group(1).casefold()
        count = int(value) if value.isdigit() else _NUM.get(value)
        if count and 0 < count <= 30:
            return f"{count}h"
    return None


def extract(text):
    """Slot values mentioned in one user message (only the slots that were mentioned)."""
    found = {}
    location = _last(_LOCATIONS, text)
    if location:
        found["location"] = location[1]
    duration = _duration(text)
    if duration:
        found["duration"] = duration
    when = _last(_MONTHS + _SEASONS + _RELATIVE, text)
    if when:
        found["when"] = when[1]
    experience = _last(_EXPERIENCE, text)
    if experience:
        found["experience"] = experience[1]
    for slot, patterns in (("companions", _COMPANIONS), ("preferences", _PREFERENCES)):
        added, removed = _tags(patterns, text)
        if slot == "companions" and len(added) > 1:
            added = [c for c in added if c != "solo"]
        if added:
            found[slot] = added
        if removed:
            found[f"{slot}_removed"] = removed
    return found


_NEGATION = re.compile(r"(?:\bне|\bбез|\bnot|\bno|\bwithout)\s+(?:(?:с|со|with|a|any|my)\s+)?$", re.I)


def _tags(patterns, text):
    """Tags mentioned positively and tags explicitly negated ('не с детьми', 'without kids')."""
    added, removed = [], []
    for value, pattern in patterns:
        for match in re.finditer(pattern, text, re.I):
            target = removed if _NEGATION.search(text[max(0, match.start() - 14):match.start()]) else added
            if value not in target:
                target.append(value)
    return [v for v in added if v not in removed], removed


def season(when, today=None):
    if when in _MONTH_NUMBER:
        return _SEASON_OF_MONTH[_MONTH_NUMBER[when]]
    if when in {"winter", "spring", "summer", "autumn"}:
        return when
    today = today or _today()
    offset = {"today": 0, "tomorrow": 1, "weekend": (5 - today.weekday()) % 7,
              "saturday": (5 - today.weekday()) % 7, "sunday": (6 - today.weekday()) % 7, "next_week": 7}.get(when)
    return None if offset is None else _SEASON_OF_MONTH[(today + timedelta(days=offset)).month]


# ---------------------------------------------------------------- state
def new_state():
    return {"version": 1, "slots": {slot: ([] if slot in {"companions", "preferences"} else None)
                                    for slot in SLOTS},
            "pending": None, "goal": None, "lang": "ru", "selected": None}


def _clean_state(state):
    clean = new_state()
    if not isinstance(state, dict):
        return clean
    slots = state.get("slots") if isinstance(state.get("slots"), dict) else {}
    for slot in SLOTS:
        value = slots.get(slot)
        if slot in {"companions", "preferences"}:
            if isinstance(value, list):
                clean["slots"][slot] = [v for v in value if isinstance(v, str)][:10]
        elif isinstance(value, str) and value.strip():
            clean["slots"][slot] = value.strip()[:80]
    if state.get("pending") in SLOTS:
        clean["pending"] = state["pending"]
    if state.get("goal") == "plan":
        clean["goal"] = "plan"
    if state.get("lang") in {"ru", "en", "ky"}:
        clean["lang"] = state["lang"]
    clean["selected"] = state.get("selected") if state.get("selected") in ROUTES else None
    return clean


def _missing(slots):
    return [slot for slot in REQUIRED if not slots[slot]]


_KY_TEXT = re.compile(
    r"[өүң]|\b(?:салам|саламатсызбы|саламатсыздарбы|канча|кантип|кандай|кайсы|кайда|качан|эмне|"
    r"саат|жарым|ишемби|тажрыйба\w*|биринчи жолу|дем алыш|менен|жок|ооба|билбейм|"
    r"болобу|барбы|ачыкпы|жабыкпы|керекпи|кабыл алабы|баргым келет|барам|барабыз|"
    r"кайра башта\w*|башынан башта\w*|барууга|аба ырайы|башталгыч|кир\w* акысы)\b", re.I)
_RU_TEXT = re.compile(r"\b(?:как|что|где|сколько|когда|хочу|давайте|привет|здравствуй\w*|"
                      r"сегодня|завтра|час(?:а|ов)?|поход|суббот\w*)\b", re.I)


def _lang(text, previous):
    latin = len(re.findall(r"[a-zA-Z]", text))
    cyrillic = len(re.findall(r"[а-яёөүң]", text, re.I))
    if _KY_TEXT.search(text):
        return "ky"
    if latin > cyrillic:
        return "en"
    if cyrillic > latin and (previous != "ky" or _RU_TEXT.search(text)):
        return "ru"
    return previous


# ---------------------------------------------------------------- wording
_LABELS = {
    "ky": {"location": "жер", "duration": "узактыгы", "when": "качан", "experience": "тажрыйба",
           "companions": "ким менен", "preferences": "каалоолор"},
    "ru": {"location": "место", "duration": "продолжительность", "when": "когда", "experience": "опыт",
           "companions": "компания", "preferences": "пожелания"},
    "en": {"location": "location", "duration": "duration", "when": "when", "experience": "experience",
           "companions": "companions", "preferences": "preferences"},
}
_ASK = {
    "ky": {"location": "Кайда барууну пландап жатасыз? Парк тууралуу текшерилген маалымат Ала-Арча боюнча бар.",
           "duration": "Канча убактыңыз бар (бир нече саат, жарым күн, бир күн же андан көп)?",
           "when": "Качан барасыз? Күндү, айды же мезгилди айтыңыз (мисалы, «ишембиде» же «июлда»).",
           "experience": "Тоого жөө чыгуу тажрыйбаңыз барбы (жок, бир аз же көп)?",
           "companions": "Ким менен барасыз (жалгыз, достор, түгөй, балдар же топ менен)?"},
    "ru": {"location": "Куда планируете пойти? Проверенные сведения о парке в документах есть только для Ала-Арчи.",
           "duration": "Сколько времени у вас есть: несколько часов, полдня, целый день или несколько дней?",
           "when": "Когда планируете: месяц, время года или конкретный день (например, «в субботу», «в июле»)?",
           "experience": "Есть ли у вас опыт походов в горы (нет / немного / большой)?",
           "companions": "С кем идёте: один, с друзьями, с партнёром, с детьми или группой?"},
    "en": {"location": "Where would you like to go? Verified park information in the documents covers Ala-Archa only.",
           "duration": "How much time do you have: a few hours, half a day, a full day or several days?",
           "when": "When are you going: a month, a season or a specific day (e.g. 'this weekend', 'in July')?",
           "experience": "Do you have any mountain hiking experience (none / some / a lot)?",
           "companions": "Who is coming: just you, friends, a partner, children or a group?"},
}
_VALUES = {
    "ky": {"novice": "башталгыч", "some": "бир аз тажрыйба", "experienced": "тажрыйбалуу",
           "solo": "жалгыз", "parents": "ата-эне менен", "children": "балдар менен", "partner": "түгөйү менен",
           "friends": "достор менен", "group": "топ менен", "dog": "ит менен", "half_day": "жарым күн",
           "winter": "кыш", "spring": "жаз", "summer": "жай", "autumn": "күз", "today": "бүгүн",
           "tomorrow": "эртең", "weekend": "дем алыш", "saturday": "ишемби", "sunday": "жекшемби",
           "next_week": "келерки апта", "unknown": "белгисиз", "waterfall": "шаркыратма", "glacier": "мөңгү",
           "lake": "көл", "cable_car": "асма жол", "food": "тамак-аш", "quiet": "тынч жер",
           "photo": "сүрөт", "cost": "баасы", "Иссык-Куль": "Ысык-Көл", "Сон-Куль": "Соң-Көл",
           "Ала-Куль": "Ала-Көл", "Джети-Огуз": "Жети-Өгүз", "Кель-Суу": "Көл-Суу", "Чон-Кемин": "Чоң-Кемин",
           "january": "январь", "february": "февраль", "march": "март", "april": "апрель",
           "may": "май", "june": "июнь", "july": "июль", "august": "август", "september": "сентябрь",
           "october": "октябрь", "november": "ноябрь", "december": "декабрь"},
    "ru": {"novice": "новичок", "some": "немного опыта", "experienced": "опытный", "solo": "один",
           "parents": "с родителями", "children": "с детьми", "partner": "с партнёром", "friends": "с друзьями", "group": "группа",
           "dog": "с собакой", "half_day": "полдня", "winter": "зима", "spring": "весна", "summer": "лето",
           "autumn": "осень", "today": "сегодня", "tomorrow": "завтра", "weekend": "выходные", "saturday": "суббота", "sunday": "воскресенье",
           "next_week": "следующая неделя", "unknown": "не определено", "waterfall": "водопад", "glacier": "ледник", "lake": "озеро",
           "cable_car": "канатная дорога", "food": "еда/кафе", "quiet": "без толп", "photo": "фото",
           "cost": "стоимость", "january": "январь", "february": "февраль", "march": "март",
           "april": "апрель", "may": "май", "june": "июнь", "july": "июль", "august": "август",
           "september": "сентябрь", "october": "октябрь", "november": "ноябрь", "december": "декабрь"},
    "en": {"half_day": "half a day", "cable_car": "cable car", "next_week": "next week", "cost": "cost",
           "some": "some experience", "parents": "with parents", "children": "with children", "partner": "with a partner",
           "friends": "with friends", "group": "group", "dog": "with a dog", "solo": "solo",
           "novice": "novice", "experienced": "experienced", "weekend": "weekend",
           **{name: name.capitalize() for name, _ in _MONTHS}, "winter": "winter", "spring": "spring",
           "summer": "summer", "autumn": "autumn", ALA_ARCHA: "Ala-Archa"},
}


def _value(value, lang):
    if isinstance(value, list):
        return ", ".join(_value(v, lang) for v in value) or "—"
    if value is None:
        return "—"
    match = re.fullmatch(r"(\d+)([hd])", value)
    if match:
        n, unit = int(match.group(1)), match.group(2)
        if lang == "ky":
            return f"{n} {'саат' if unit == 'h' else 'күн'}"
        if lang == "en":
            return f"{n} {'hour' if unit == 'h' else 'day'}{'' if n == 1 else 's'}"
        forms = ("час", "часа", "часов") if unit == "h" else ("день", "дня", "дней")
        form = forms[0] if n % 10 == 1 and n % 100 != 11 else forms[1] if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else forms[2]
        return f"{n} {form}"
    return _VALUES[lang].get(value, value)


# ---------------------------------------------------------------- local planning evidence
@lru_cache(maxsize=1)
def guide():
    with (rag.ROOT / "data" / "ala_archa_sources.json").open(encoding="utf-8") as file:
        return json.load(file)


_MONTHS_GEN = ("января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа",
               "сентября", "октября", "ноября", "декабря")
_WEEKDAYS = {"ky": ("дүйшөмбү", "шейшемби", "шаршемби", "бейшемби", "жума", "ишемби", "жекшемби"),
             "ru": ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"),
             "en": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")}
# Facts below restate data/ala_archa_sources.json["trails"]; keep the two in sync.
ROUTES = {
    "broken_heart": {
        "ky": ("«Сынган жүрөк» аскасы", "жеңил", "бир тарапка 1,2 км · 180–255 м өйдө · "
               "парк убактысын көрсөткөн эмес · гиддин кереги жок"),
        "ru": ("Скала «Разбитое сердце»", "лёгкий", "1,2 км в одну сторону · набор 180–255 м · "
                                                  "время парк не приводит · гид не нужен"),
        "en": ("Broken Heart rock", "easy", "1.2 km one way · +180–255 m · no published time · no guide needed"),
        "hours": None},
    "tepshi": {
        "ky": ("Тепши платосу", "жеңил", "бир тарапка 1,8–2 км · 260–420 м өйдө · барып келүү 3–4 саат"),
        "ru": ("Плато Тепши", "лёгкий", "1,8–2 км в одну сторону · набор 260–420 м · "
                                        "3–4 ч туда и обратно"),
        "en": ("Tepshi plateau", "easy", "1.8–2 km one way · +260–420 m · 3–4 h round trip"),
        "hours": (3, 4)},
    "ak_sai": {
        "ky": ("Ак-Сай шаркыратмасы", "орточо", "бир тарапка 3,9–5 км · 700 м өйдө · барып келүү 4–6 саат"),
        "ru": ("Водопад Ак-Сай", "средний", "3,9–5 км в одну сторону · набор 700 м · 4–6 ч туда и обратно"),
        "en": ("Ak-Sai waterfall", "moderate", "3.9–5 km one way · +700 m · 4–6 h round trip"),
        "hours": (4, 6)},
}


def resolve_date(when, today=None):
    """Concrete calendar date for relative days; None for months, seasons or unknown."""
    today = today or _today()
    offset = {"today": 0, "tomorrow": 1, "saturday": (5 - today.weekday()) % 7,
              "sunday": (6 - today.weekday()) % 7, "weekend": (5 - today.weekday()) % 7,
              }.get(when)
    return None if offset is None else today + timedelta(days=offset)


def _date_label(when, lang, today=None):
    day = resolve_date(when, today)
    if day is None:
        return _value(when, lang)
    if when == "weekend":
        sunday = day + timedelta(days=1)
        if lang == "ky":
            month = _value(_MONTHS[day.month - 1][0], lang)
            if day.month != sunday.month:
                month_end = _value(_MONTHS[sunday.month - 1][0], lang)
                return f"дем алыш, {day.day}-{month} – {sunday.day}-{month_end}"
            return f"дем алыш, {day.day}–{sunday.day}-{month}"
        if lang == "en":
            return f"weekend, {day.strftime('%B')} {day.day}–{sunday.day}"
        return f"выходные, {day.day}–{sunday.day} {_MONTHS_GEN[sunday.month - 1]}"
    weekday = _WEEKDAYS[lang][day.weekday()]
    if lang == "ky":
        return f"{weekday}, {day.day}-{_value(_MONTHS[day.month - 1][0], lang)}"
    if lang == "en":
        return f"{weekday}, {day.strftime('%B')} {day.day}"
    return f"{weekday}, {day.day} {_MONTHS_GEN[day.month - 1]}"


def hours_of(duration):
    """Walking window in hours; inf for multi-day trips; None when unknown."""
    if not duration:
        return None
    match = re.fullmatch(r"(\d+)([hd])", duration)
    if match:
        n = int(match.group(1))
        return n if match.group(2) == "h" else 8 if n == 1 else float("inf")
    return {"half_day": 5, "1d": 8, "2d": float("inf")}.get(duration)


def choose_routes(hours, experience, winter):
    """Primary route and, only when both are documented, one alternative to compare."""
    if hours is None or hours < 4:
        return "broken_heart", ("tepshi" if hours is not None and hours >= 3 else None)
    if hours < 8 or experience in (None, "novice") or winter:
        return "tepshi", "broken_heart"
    return "tepshi", "ak_sai"


def _months_of(when):
    if when in _MONTH_NUMBER:
        return {_MONTH_NUMBER[when]}
    day = resolve_date(when)
    if day:
        return {day.month}
    return {"winter": {12, 1, 2}, "spring": {3, 4, 5}, "summer": {6, 7, 8},
            "autumn": {9, 10, 11}}.get(when, set())


_CARD_TEXT = {
    "ky": {
        "heading": "Жөө жүрүш планы", "goal": "Жүрүштүн максаты", "compare": "Башка вариант",
        "timeline": "Убакыт", "pack_title": "Ала турган буюмдар", "checks": "Жолго чыгардан мурун текшериңиз",
        "missing": "Тактай турган нерселер", "sources": "Булактар",
        "unknown_place": "Текшерилген материалдарда «{place}» боюнча чыйырлар сүрөттөлгөн эмес. "
                         "Жергиликтүү маалымат борборунан же гидден барып келүүгө ылайыктуу кыска, "
                         "белгиленген чыйырды сураңыз.",
        "travel_out": "Бишкектен парктын өткөрмө бекетине чейин автоунаа же такси менен 40–50 мүнөт",
        "walk_split": "Альплагерден жөө жүрүү. Сиздеги {total} барып келүү убактысын камтыса, "
                      "болжол менен {walk} калат. Жолго өзүнчө убакыт бөлсөңүз, толук {total} бар.",
        "walk_full": "Альплагерден бөлгөн убактыңыздын чегинде жөө жүрүңүз",
        "turn": "Жөө жүрүүгө бөлгөн убакыттын жарымы өткөндө, көздөгөн жерге жетпесеңиз да кайра кайтыңыз",
        "travel_back": "Бишкекке кайтуу 40–50 мүнөт",
        "pack": ["Суу", "Жылуу кийим, анткени бийикте салкыныраак болот",
                 "Калпак, күндөн коргоочу көз айнек жана крем", "Чыйырга ылайыктуу бут кийим"],
        "ticks": "Кенеден коргоочу каражат (кене энцефалити апрелден сентябрга чейин көбүрөөк кездешет)",
        "forecast": "Жүрүш күнүнө ({date}) карата жаңы аба ырайы божомолун караңыз",
        "office": "Чыйырдын абалын парк кеңсесинен сураңыз. Дүйшөмбү–жума, 09:00–17:30, +996 312 883 204",
        "office_weekend": " (дем алышта кеңсе жабык, жума күнү чалыңыз)",
        "winter": "Парктын сайтында чыйырдын кышкы абалы берилген эмес. Кар жана муз тууралуу өзүнчө сураңыз",
        "transport": "Бензин жана дизель менен жүргөн жеке автоунаалар паркка киргизилбейт. Такси же № 1 автобус "
                     "менен барыңыз (жадыбал 2025-жылдын май айына таандык, тактап алыңыз)",
        "entry": "Кирүү акысы терминал, QR-код же банк картасы менен төлөнөт. 2026-жылдын 11-июнундагы "
                 "баа тизмеси боюнча чоңдорго 250 сом, 7–14 жаштагы балдарга 180 сом, 7 жашка чейинкилерге акысыз",
        "mudflow": "Сирена жана «Alarm. MUDFLOW» белгиси сел коркунучун билдирет. Дарыянын нугуна жакын турбаңыз",
        "weather_turn": "Аба ырайы бузулса, ылдый түшүңүз. Шашылыш жардам үчүн 112 номерине чалыңыз",
        "family": "Ылдамдыкты жана тыныгууларды топтогу эң жай баскан адамга ылайыктаңыз",
        "need_travel": "Сиздеги {total} барып келүү убактысын камтыйбы?",
        "need_companions": "Ким менен барасыз",
        "need_experience": "Тоого чыгуу тажрыйбаңыз",
        "need_live": "Учурдагы аба ырайын жана чыйырдын ачыктыгын жаңы маалыматтан тактаңыз",
        "no_route": "Бул жер боюнча текшерилген маршрут жок",
        "alt_fit": "{name} ({level}). {facts}. {fit}",
        "fit_tight": "{total} араң жетет, ага барып келүү убактысы кирбегенде гана",
        "fit_ok": "Негизги максатка жеткенден кийин күчүңүз калса, ушул жолду тандасаңыз болот",
        "fit_short": "Чарчап калсаңыз же аба ырайы бузулса, кыскараак жолду тандаңыз",
        "fit_harder": "Бул жол оорураак, 700 м өйдө чыгасыз",
        "why_broken_heart": "Парктын эң кыска белгиленген чыйыры биринчи жүрүшкө ылайыктуу.",
        "why_tepshi": "Жеңил чыйыр «Сынган жүрөк» аскасынан ары уланат.",
        "intro_known": "Жүрүш планы даяр. Максат — {route}. Планды жүктөп же басып чыгара аласыз.",
        "intro_unknown": "Жалпы план даяр. Материалдарда «{place}» боюнча текшерилген маршрут жок.",
    },
    "ru": {
        "heading": "Карточка похода", "goal": "Цель прогулки", "compare": "Другой вариант",
        "timeline": "Время", "pack_title": "Взять с собой", "checks": "Проверить перед выездом",
        "missing": "Пока неизвестно", "sources": "Источники", "unknown_place":
            "Для «{place}» в проверенных материалах нет описания троп. Выберите короткую маркированную "
            "прогулку туда и обратно у местного визит-центра или гида.",
        "travel_out": "Бишкек → КПП парка: 40–50 мин на машине или такси",
        "walk_split": "Прогулка от Альплагеря: около {walk}, если дорога входит в ваши {total}; "
                      "без дороги — все {total}",
        "walk_full": "Прогулка от Альплагеря: в пределах выбранного времени",
        "turn": "Развернитесь, когда пройдёт половина времени на прогулку, даже если не дошли",
        "travel_back": "Обратно в Бишкек: 40–50 мин",
        "pack": ["Вода", "Тёплый слой — выше становится прохладнее", "Шляпа, очки и солнцезащитный крем",
                 "Обувь, в которой можно идти по тропе"],
        "ticks": "Средство от клещей (клещевой энцефалит чаще с апреля по сентябрь)",
        "forecast": "Свежий прогноз на день выхода ({date}): текущей погоды в материалах нет",
        "office": "Позвоните в офис парка: пн–пт 09:00–17:30, +996 312 883 204 — спросите о состоянии тропы",
        "office_weekend": " (в выходные офис не работает — звоните в пятницу)",
        "winter": "Сайт парка не описывает зимние условия троп: отдельно спросите про снег и лёд",
        "transport": "Бензиновые и дизельные машины в парк не пускают — такси или автобус № 1 "
                     "(расписание на май 2025 года, проверьте)",
        "entry": "Вход оплачивается безналично (терминал, QR, карта); по прейскуранту от 11.06.2026 — "
                 "250 сом взрослым, 180 детям 7–14 лет, до 7 лет бесплатно",
        "mudflow": "Сирена и «Alarm. MUDFLOW» — риск селя: не оставайтесь в русле реки",
        "weather_turn": "Если погода портится — спускайтесь. Экстренная помощь — 112",
        "family": "Темп и остановки — по самому медленному в компании",
        "need_travel": "Входит ли дорога в {total}?",
        "need_companions": "С кем идёте",
        "need_experience": "Ваш опыт в горах",
        "need_live": "Текущая погода и открытость тропы — только из свежих источников",
        "no_route": "Подтверждённого маршрута для этого места нет",
        "alt_fit": "{name} ({level}): {facts}. {fit}",
        "fit_tight": "В {total} впритык и только если дорога не входит в это время",
        "fit_ok": "Подойдёт, если хватит сил после основной цели",
        "fit_short": "Запасной короткий вариант, если устанете или испортится погода",
        "fit_harder": "Сложнее: набор 700 м",
        "why_broken_heart": "Самый короткий маркированный маршрут парка — хорошая первая цель.",
        "why_tepshi": "Лёгкий маршрут, который продолжает тропу к «Разбитому сердцу».",
        "intro_known": "Собрал карточку: {route}. Её можно скачать или распечатать.",
        "intro_unknown": "Собрал общую карточку: проверенного маршрута для «{place}» в материалах нет.",
    },
    "en": {
        "heading": "Hike card", "goal": "Walk goal", "compare": "Another option",
        "timeline": "Timing", "pack_title": "Pack", "checks": "Check before leaving",
        "missing": "Still unknown", "sources": "Sources", "unknown_place":
            "The verified materials describe no trails for '{place}'. Ask the local visitor centre or a guide "
            "for a short marked out-and-back walk.",
        "travel_out": "Bishkek → park checkpoint: 40–50 min by car or taxi",
        "walk_split": "Walk from Alplager: about {walk} if travel is inside your {total}; all {total} otherwise",
        "walk_full": "Walk from Alplager: within your chosen time",
        "turn": "Turn back at half of your walking time, even if you have not arrived",
        "travel_back": "Back to Bishkek: 40–50 min",
        "pack": ["Water", "A warm layer — it gets cooler higher up", "Hat, sunglasses and sun cream",
                 "Shoes you can walk a trail in"],
        "ticks": "Tick repellent (tick-borne encephalitis peaks April–September)",
        "forecast": "A fresh forecast for your day ({date}): the materials hold no live weather",
        "office": "Call the park office: Mon–Fri 09:00–17:30, +996 312 883 204 — ask about the trail",
        "office_weekend": " (closed at weekends — call on Friday)",
        "winter": "The park site does not describe winter trail conditions: ask about snow and ice",
        "transport": "Petrol and diesel cars are not allowed into the park — take a taxi or bus No. 1 "
                     "(May 2025 timetable, check it)",
        "entry": "Entry is cashless (terminal, QR, card); per the 11 June 2026 price list: 250 som adults, "
                 "180 children 7–14, under 7 free",
        "mudflow": "A siren and 'Alarm. MUDFLOW' mean mudflow risk: get out of the riverbed",
        "weather_turn": "If the weather turns, head down. Emergency: 112",
        "family": "Set the pace and breaks by the slowest person",
        "need_travel": "Does your {total} include travel?",
        "need_companions": "Who is coming",
        "need_experience": "Your mountain experience",
        "need_live": "Current weather and trail status — only from fresh sources",
        "no_route": "No verified route for this place",
        "alt_fit": "{name} ({level}): {facts}. {fit}",
        "fit_tight": "Tight for {total}, and only if travel is not included",
        "fit_ok": "Fits if you still have energy after the main goal",
        "fit_short": "Short fallback if you tire or the weather turns",
        "fit_harder": "Harder: 700 m of ascent",
        "why_broken_heart": "The park's shortest marked trail — a good first goal.",
        "why_tepshi": "An easy trail that continues past Broken Heart rock.",
        "intro_known": "Your hike card: {route}. You can download or print it.",
        "intro_unknown": "A general card: the materials hold no verified route for '{place}'.",
    },
}


def _hours_text(hours, lang):
    if hours == int(hours):
        return _value(f"{int(hours)}h", lang)
    whole = int(hours)
    if lang == "en":
        return f"{hours:g} hours"
    if lang == "ky":
        return f"{hours:g}".replace(".", ",") + " саат"
    return f"{whole},5 часа" if hours - whole == 0.5 else f"{hours:g} ч"


def build_card(slots, lang="ru", today=None):
    """Structured, printable plan. Every place fact comes from data/ala_archa_sources.json."""
    lang = lang if lang in _CARD_TEXT else "ru"
    t = _CARD_TEXT[lang]
    known = slots["location"] == ALA_ARCHA
    months = _months_of(slots["when"])
    winter = bool(months & {12, 1, 2}) or season(slots["when"], today) == "winter"
    family = any(item in slots["companions"] for item in ("parents", "children"))
    hours = hours_of(slots["duration"])
    total = _value(slots["duration"], lang)
    date_label = _date_label(slots["when"], lang, today)
    card = {"place": _value(slots["location"], lang), "duration": total, "date": date_label,
            "season": _value(season(slots["when"], today), lang) if season(slots["when"], today) else None,
            "people": [v for v in (_value(slots["experience"], lang) if slots["experience"] else None,
                                   _value(slots["companions"], lang) if slots["companions"] else None) if v],
            "known_place": known, "lang": lang, "heading": t["heading"], "labels": t}
    missing = []
    if known:
        primary, alternative = choose_routes(hours, slots["experience"], winter)
        name, level, facts = ROUTES[primary][lang]
        card["route"] = {"id": primary, "name": name, "level": level, "facts": facts,
                         "why": t[f"why_{primary}"]}
        if alternative:
            alt_name, alt_level, alt_facts = ROUTES[alternative][lang]
            fit = ("fit_tight" if alternative == "tepshi" and hours is not None and hours < 4 else
                   "fit_short" if alternative == "broken_heart" else
                   "fit_harder" if alternative == "ak_sai" else "fit_ok")
            card["alternative"] = {"id": alternative, "name": alt_name, "level": alt_level,
                                   "facts": alt_facts, "fit": t[fit].format(total=total)}
        timeline = [t["travel_out"]]
        if hours is not None and hours != float("inf") and hours > 1.5:
            walk = max(hours - 1.5, 0.5)
            timeline.append(t["walk_split"].format(walk=_hours_text(walk, lang), total=total))
            missing.append(t["need_travel"].format(total=total))
        else:
            timeline.append(t["walk_full"])
        timeline += [t["turn"], t["travel_back"]]
        card["timeline"] = timeline
        pack = list(t["pack"])
        if months & set(range(4, 10)) or (not months and not winter):
            pack.append(t["ticks"])
        card["pack"] = pack
        weekend = slots["when"] in {"saturday", "sunday", "weekend"}
        checks = [t["forecast"].format(date=date_label),
                  t["office"] + (t["office_weekend"] if weekend else "")]
        if winter:
            checks.append(t["winter"])
        checks += [t["transport"], t["entry"]]
        if family:
            checks.append(t["family"])
        checks += [t["mudflow"], t["weather_turn"]]
        card["checks"] = checks
        sources = [guide()[key] for key in ("trails", "visit", "transport", "entry", "safety")]
    else:
        card["route"] = {"id": None, "name": t["no_route"], "level": "", "facts": "",
                         "why": t["unknown_place"].format(place=card["place"])}
        card["timeline"] = [t["turn"]]
        card["pack"] = list(t["pack"])
        card["checks"] = [t["forecast"].format(date=date_label), t["weather_turn"].split(".")[0] + "."]
        if family:
            card["checks"].append(t["family"])
        sources = []
    if not slots["companions"]:
        missing.append(t["need_companions"])
    if not slots["experience"]:
        missing.append(t["need_experience"])
    missing.append(t["need_live"])
    card["missing"] = missing
    # one entry per distinct page, so the card does not repeat the same link
    seen = {}
    for item in sources:
        seen.setdefault(item["url"], {"title": item["title"], "url": item["url"]})
    card["sources"] = list(seen.values())
    return card, sources


_TITLE = {"pack": "pack_title"}


def card_markdown(card):
    t = card["labels"]
    lines = [f"### {card['heading']} · {card['place']}", "",
             f"**{card['duration']} · {card['date']}**" + (f" · {card['season']}" if card.get("season") else "")]
    if card["people"]:
        lines += ["", " · ".join(card["people"])]
    route = card["route"]
    lines += ["", f"**{t['goal']}: {route['name']}**" + (f" — {route['level']}" if route["level"] else "")]
    if route["facts"]:
        lines.append(route["facts"])
    lines.append(route["why"])
    if card.get("alternative"):
        alt = card["alternative"]
        lines += ["", f"**{t['compare']}:** " + t["alt_fit"].format(
            name=alt["name"], level=alt["level"], facts=alt["facts"], fit=alt["fit"])]
    for key in ("timeline", "pack", "checks", "missing"):
        lines += ["", f"**{t[_TITLE.get(key, key)]}**", ""] + [f"- {item}" for item in card[key]]
    if card["sources"]:
        lines += ["", f"**{t['sources']}**", ""] + [f"- [{s['title']}]({s['url']})" for s in card["sources"]]
    return "\n".join(lines)


def card_html(card):
    """Self-contained printable page (download, then print or save as PDF)."""
    from html import escape

    t = card["labels"]
    route = card["route"]
    section = lambda key: (f"<h3>{escape(t[_TITLE.get(key, key)])}</h3><ul>"
                           + "".join(f"<li>{escape(item)}</li>" for item in card[key]) + "</ul>")
    alt = card.get("alternative")
    alt_html = (f"<div class='alt'><b>{escape(t['compare'])}:</b> {escape(alt['name'])} "
                f"({escape(alt['level'])}) — {escape(alt['facts'])}. {escape(alt['fit'])}</div>" if alt else "")
    sources = "".join(f"<li><a href='{escape(s['url'])}'>{escape(s['title'])}</a> — {escape(s['url'])}</li>"
                      for s in card["sources"])
    return f"""<!DOCTYPE html><html lang="{card['lang']}"><head><meta charset="utf-8">
<title>{escape(card['heading'])} · {escape(card['place'])}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:720px;margin:2em auto;color:#1d2b24;line-height:1.45}}
.hero{{background:#1f5c45;color:#fff;border-radius:12px;padding:16px 20px}}.hero h1{{margin:0 0 4px;font-size:1.5em}}
.goal{{border:2px solid #1f5c45;border-radius:12px;padding:12px 16px;margin:16px 0}}
.alt{{background:#eef4f0;border-radius:8px;padding:10px 14px}}h3{{margin:18px 0 6px;color:#1f5c45}}
li{{margin:3px 0}}@media print{{.hero{{-webkit-print-color-adjust:exact;print-color-adjust:exact}}}}</style>
</head><body><div class="hero"><h1>{escape(card['heading'])} · {escape(card['place'])}</h1>
<div>{escape(card['duration'])} · {escape(card['date'])}{(' · ' + escape(card['season'])) if card.get('season') else ''}</div>
<div>{escape(' · '.join(card['people']))}</div></div>
<div class="goal"><b>{escape(t['goal'])}: {escape(route['name'])}</b> {escape(route['level'])}<br>
{escape(route['facts'])}<br>{escape(route['why'])}</div>{alt_html}
{section('timeline')}{section('pack')}{section('checks')}{section('missing')}
{f"<h3>{escape(t['sources'])}</h3><ul>{sources}</ul>" if sources else ''}
</body></html>"""


def build_plan(slots, lang="ru"):
    """Markdown card and its sources (kept for callers of the previous contract)."""
    card, sources = build_card(slots, lang)
    return card_markdown(card), sources


# ---------------------------------------------------------------- direct questions
_PAY_METHOD = re.compile(r"как\s+(?:там\s+)?(?:оплат|оплач|плат)|принима\w*\s+налич|"
                         r"можно ли\s+(?:оплат|карт)|налич\w*.*(?:плат|вход)|how\s+.*\bpay\b|cash or card|"
                         r"(?:кантип|кандай|карта\w*|накталай|\bqr\b).*төлө|төлө.*(?:кантип|болобу)|"
                         r"(?:накталай|карта\w*).*кабыл алабы", re.I)
_ENTRY_PRICE = re.compile(r"сколько стоит|стоимост|цен[аыу]|тариф|сом\b|how much|price|\bfee|"
                          r"акысы|баасы|канча\s+(?:сом|турат)|(?:кирүү|кириш\w*|билет\w*)\s+канча|акысыз|бекер", re.I)
_ENTRY_TERM = re.compile(r"\b(?:кирүү|кириш\w*|киргенге|киргенде|вход\w*|entry|entrance)\b", re.I)
_LIVE = re.compile(r"прогноз|погод\w*.*(?:сегодня|завтра|на следующ)|"
                   r"(?:троп\w*|маршрут\w*).*(?:открыт|закрыт|сегодня)|"
                   r"(?:дожд|снег|ветр|гроз|холодно|жарко).*(?:сегодня|завтра)|"
                   r"(?:сегодня|завтра).*(?:дожд|снег|ветр|гроз|холодно|жарко)|"
                   r"(?:rain|snow|wind|storm).*(?:today|tomorrow)|(?:today|tomorrow).*(?:rain|snow|wind|storm)|"
                   r"weather.*(?:today|tomorrow|next)|forecast|trail.*(?:open|closed)|"
                   r"аба\s+ырайы\s+божомол|аба\s+ырайы.*(?:кандай|бүгүн|эртең)|"
                   r"(?:бүгүн|эртең).*аба\s+ырайы|(?:чыйыр|жол|маршрут|парк).*(?:ачыкпы|жабыкпы)", re.I)
_VAGUE = re.compile(r"^(?:ну как там|что мне делать|помоги|any advice|help me|жардам бериңиз)[?! .]*$", re.I)
_NARROW = re.compile(r"правил|разрешен|\brules?\b|что взять|как оплат|как добрат|как доех|сколько стоит|кафе\s+барбы|есть ли.*кафе|"
                     r"what (?:should i|to) (?:bring|pack)|how (?:do i|to) (?:pay|get)|"
                     r"акысы|баасы|канча\s+(?:сом|турат|убакыт)|кантип\s+(?:бар|жет|төлө)|"
                     r"эмне\w*\s+(?:алып|кий)|автобус.*(?:барбы|кайсы|кайдан)|"
                     r"эреже|керекпи|уруксат|накталай|кабыл алабы|(?:кирүү|кириш\w*|билет\w*)\s+канча|"
                     r"(?:чыйыр|маршрут).*(?:кандай|кайсы|жеңил)|(?:кандай|кайсы).*(?:чыйыр|маршрут)", re.I)
_BROAD = re.compile(r"спланир|состав\w*.*план|перв\w*.*поход|как.*впервые|"
                    r"plan\b|itinerary|first.*hike|план\w*.*түз|планда|биринчи жолу.*(?:бар|чык)|"
                    r"баргым келет", re.I)


# Narrow park questions are answered from the curated, attributed park pages first.
_PARK_TOPICS = [
    ("entry", "permits", r"оплат|оплач|плат[иья]|налич|карт[ауой]|\bqr\b|вход\w*.*(?:стоит|цен|сом)|"
                         r"сколько стоит|билет|тариф|\bpay\b|\bfee|ticket|entry|entrance|cash|"
                         r"кирүү|кириш|киргенге|киргенде|төлө|накталай"),
    ("transport", "gear", r"добрат|доех|доезж|автобус|такси|машин|парков|электромоб|бишкек|"
                          r"get there|getting there|\bbus\b|taxi|\bcar\b|parking|кантип\s+(?:бар|жет)|унаа"),
    ("visit", "gear", r"что взять|взять с собой|что над[её]ть|одежд|обув|what (?:should i |to )?(?:bring|pack|wear)|"
                      r"эмне\w*\s+(?:алып|кий)|кийим|жабдык"),
    ("trails", "gear", r"маршрут|троп|разбит\w* сердц|тепши|ак-?сай|рацек|сколько идти|сколько времени|"
                       r"сложн|\bгид|trail|route|broken heart|tepshi|waterfall|guide|how long|"
                       r"чыйыр|сынган жүрөк|шаркыратма|канча\s+(?:убакыт|жүрүш)|жеңил"),
    ("safety", "weather", r"\bсел[ьяи]\b|сирен|тревог|\balarm|siren|клещ|опасн|безопас|112|офис|позвон|телефон|mudflow|tick|emergency|"
                          r"office|phone|safe|\bсел\b|кене|коркунуч|коопсуз|кеңсе|чал"),
]


def _park_passages(text, location):
    entry_price = _ENTRY_TERM.search(text) and _ENTRY_PRICE.search(text)
    about_park = location == ALA_ARCHA or re.search(_LOCATIONS[0][1], text, re.I) or (
        location is None and (_PAY_METHOD.search(text) or entry_price))
    if not about_park:
        return [], None
    keys = [(key, topic) for key, topic, pattern in _PARK_TOPICS
            if (key == "entry" and entry_price) or re.search(pattern, text, re.I)]
    if not keys and re.search(_LOCATIONS[0][1], text, re.I):
        keys = [(key, topic) for key, topic, _ in _PARK_TOPICS]
    return [guide()[key] for key, _ in keys], (keys[0][1] if keys else None)


def _ask(text, state, ask_docs):
    started = perf_counter()
    routing = classify(text)
    timings = {"classification": perf_counter() - started}
    question = text.strip()
    lang = state["lang"]
    location = state["slots"]["location"]
    passages, park_topic = _park_passages(question, location)
    scoped = bool(passages)
    full_question = question
    if location and location.casefold() not in question.casefold():
        full_question += f" ({location})"
    if scoped:
        context = {"en": "Ala-Archa park; answer from the park's published visitor pages",
                   "ru": "парк Ала-Арча; по опубликованным страницам парка",
                   "ky": "Ала-Арча паркынын жарыяланган маалыматтары боюнча"}[lang]
        question = f"{question} ({context})"
    else:
        question = full_question
    trace = []
    topic = park_topic if scoped else routing["topic"]
    language = {"answer_language": "ky"} if lang == "ky" else {}
    query_passages = [{**p, "excerpt": p.get("excerpt_ky", p["excerpt"])} for p in passages] if lang == "ky" else passages
    result = ask_docs(question, topic, trace=trace, timings=timings, **language,
                      **({"passages": query_passages} if scoped else {}))
    if scoped and result.get("status") == "no_answer":
        # A retrieval miss can benefit from a broader search; a backend error cannot.
        trace.clear()
        topic = routing["topic"]
        result = ask_docs(full_question, topic, trace=trace, timings=timings, **language)
        scoped = False
    answer = result.get("answer", "")
    if lang == "ky" and result.get("status") == "error":
        answer = "Документтер боюнча жооп издөөдө ката кетти."
    if scoped and not location and not re.search(_LOCATIONS[0][1], text, re.I) and answer and result.get("status") == "ok":
        prefix = {"en": "For Ala-Archa, ", "ru": "Если речь об Ала-Арче, ", "ky": "Ала-Арча боюнча, "}[lang]
        answer = prefix + answer[0].lower() + answer[1:]
    # Any quoted tariff is a dated snapshot, whether or not the user asked for the price.
    quoted_price = answer and re.search(r"\d+\s*(?:сом|som)", answer, re.I)
    price_snapshot = passages and guide()["entry"] in passages and (
        quoted_price or (scoped and _ENTRY_PRICE.search(text) and not _PAY_METHOD.search(text)))
    if price_snapshot and answer and result.get("status") == "ok":
        answer += {"en": " The park's visitor page cites the 11 June 2026 price list. Check the current price with the park.",
                   "ru": " Памятка парка ссылается на прейскурант от 11 июня 2026 года. Действующую цену уточните у парка.",
                   "ky": " Парктын маалымдамасы 2026-жылдын 11-июнундагы баа тизмесине шилтеме берет. "
                         "Азыркы бааны парктан тактаңыз."}[lang]
    return {**result, "answer": answer, "plan": "", **routing, "topic": topic,
            "classified_topic": routing["topic"],
            "timings": {key: round(value, 3) for key, value in timings.items()},
            "retrieval": [{key: item[key] for key in ("title", "url", "cosine")} for item in trace]}


# ---------------------------------------------------------------- main entry point
_MSG = {
    "ky": {"intro": "Тоого жаңы чыккандарга жеңил жөө жүрүштү пландап берем.",
           "need": "План түзүү үчүн төмөнкүлөрдү тактаңыз.",
           "updated": "Пландагы өзгөрүүлөр — {changes}.",
           "greet": "Саламатсызбы! Жеңил жөө жүрүштү пландап же документтердеги эрежелер, жабдыктар жана "
                    "тоо оорусу боюнча суроолоруңузга жооп бере алам.",
           "reset": "Кайра баштайлы.", "empty": "Сурооңузду же каалооңузду жазыңыз."},
    "ru": {"intro": "Помогу спланировать простой поход для новичка.", "need": "Чтобы составить план, уточните:",
           "updated": "Учёл: {changes}.", "greet": "Здравствуйте! Могу составить план похода для новичка "
           "или ответить на конкретный вопрос по документам (правила, снаряжение, горная болезнь).",
           "unsupported": "Для места «{location}» в документах нет проверенных сведений о парке и тропах, "
                          "поэтому план я не составлю. Проверенные данные есть по Ала-Арче — напишите "
                          "«Ала-Арча», чтобы получить план, или задайте конкретный вопрос.",
           "ready": "План готов ({summary}). Текущие условия неизвестны — проверьте прогноз перед выездом.",
           "reset": "Начинаем заново.", "empty": "Введите непустое сообщение."},
    "en": {"intro": "I can help plan a simple beginner hike.", "need": "To build the plan, please tell me:",
           "updated": "Noted: {changes}.", "greet": "Hello! I can build a beginner hiking plan or answer a "
           "specific question from the documents (rules, gear, altitude sickness).",
           "unsupported": "The documents hold no verified park or trail information for '{location}', so I "
                          "won't build a plan for it. Verified data exists for Ala-Archa — write 'Ala-Archa' "
                          "for a plan, or ask a specific question.",
           "ready": "Your plan is ready ({summary}). Current conditions are unknown — check the forecast before you go.",
           "reset": "Starting over.", "empty": "Please enter a non-empty message."},
}


def _reply(state, answer, status, *, sources=(), plan="", topic=None, confidence=None):
    return {"answer": answer, "status": status, "sources": list(sources), "plan": plan,
            "state": state, "topic": topic, "confidence": confidence}


def respond(text, state=None, *, ask_docs=None):
    """One dialogue turn. `ask_docs` defaults to rag.ask_docs (real LM Studio)."""
    ask_docs = ask_docs or rag.ask_docs
    state = _clean_state(deepcopy(state))
    if not isinstance(text, str) or not text.strip():
        return _reply(state, _MSG[state["lang"]]["empty"], "error", confidence=None)
    text = text.strip()[:2000]
    state["lang"] = _lang(text, state["lang"])
    msg = _MSG[state["lang"]]
    prefix = ""
    if _RESET.match(text):
        lang, state = state["lang"], new_state()
        state["lang"] = lang
        text = _RESET.sub("", text).strip(" ,.:;!-")
        prefix = msg["reset"] + " "
        if not text:
            state["pending"] = "location"
            return _reply(state, prefix + msg["intro"] + " " + _ASK[lang]["location"], "clarify")

    found = extract(text)
    live = bool(_LIVE.search(text))
    if live:
        # A live-conditions question fills gaps but does not rewrite the plan being built.
        found = {k: v for k, v in found.items() if not state['slots'].get(k.replace('_removed', ''))}
    pending = state["pending"]
    is_question = bool(_QUESTION.search(text))
    if pending and pending not in found and len(text.split()) <= 4 and "?" not in text:
        reply = text.strip(" .!,")
        for value, pattern in _PENDING_REPLIES.get(pending, ()):
            if re.fullmatch(rf"(?:{pattern})", reply, re.I):
                found[pending] = value
                break
        else:
            if pending == "location" and not is_question and not _DONT_KNOW.fullmatch(text) and not found:
                found["location"] = reply[:80]
    plan_intent = bool(_PLAN.search(text) and (not is_question or _BROAD.search(text))
                       and not _NARROW.search(text))
    if _VAGUE.fullmatch(text):
        return _reply(state, _ASK[state["lang"]]["location"], "clarify")
    old_location = state["slots"]["location"]
    if found.get("location") and old_location and found["location"] != old_location:
        alternative = re.search(r"может лучше|всё-таки|все-таки|а если|а может|или лучше|"
                                r"instead|what about|how about|what if", text, re.I)
        state["slots"]["preferences"] = []
        if not alternative:
            for key in ("duration", "when", "companions"):
                state["slots"][key] = [] if key == "companions" else None
        state["selected"] = None
    in_planning = bool(pending) or state["goal"] == "plan"
    changes, updated = [], []
    for slot in SLOTS:
        if slot not in found and f"{slot}_removed" not in found:
            continue
        current = state["slots"][slot]
        if slot == "preferences":
            value = list(dict.fromkeys(current + found.get(slot, [])))
        elif slot == "companions":
            # A positive mention restates the group; a bare negation only removes.
            value = found.get(slot) or list(current)
        else:
            value = found[slot]
        if slot in {"companions", "preferences"}:
            value = [v for v in value if v not in found.get(f"{slot}_removed", [])]
        if state["slots"][slot] != value:
            updated.append(slot)
            if state["slots"][slot]:
                changes.append(f"{_LABELS[state['lang']][slot]} → {_value(value, state['lang'])}")
            state["slots"][slot] = value

    if live:
        # Remember the place and date from the question, but never invent live conditions.
        return _live_reply(state)
    # A question is answered directly unless it corrects the plan being built ("А если в августе?").
    if _PAY_METHOD.search(text) or (is_question and (_NARROW.search(text) or
            (not plan_intent and not (updated and in_planning)))):
        state["pending"] = None
        return {**_ask(text, state, ask_docs), "state": state}
    if not (plan_intent or found or state["goal"] == "plan"):
        if _GREETING.match(text):
            return _reply(state, prefix + msg["greet"], "clarify")
        state["pending"] = None
        return {**_ask(text, state, ask_docs), "state": state}

    first_turn = state["goal"] != "plan"
    state["goal"] = "plan"
    if changes:
        prefix += msg["updated"].format(changes="; ".join(changes)) + " "
    slots = state["slots"]
    missing = _missing(slots)
    if missing:
        state["pending"] = missing[0]
        lang = state["lang"]
        if set(missing[:2]) == {"duration", "when"}:
            questions, lead = _ASK_TIME_AND_DAY[lang], ""
        else:
            questions = " ".join(_ASK[lang][slot] for slot in missing[:2])
            lead = msg["need"] if len(missing) > 1 else ""
        sources = []
        if slots["location"] == ALA_ARCHA and (first_turn or "location" in updated):
            intro = _ORIENTATION[lang] + " "
            if slots["experience"] == "novice":
                intro = _NOVICE_NOTE[lang] + " " + intro
            sources = [guide()["trails"], guide()["transport"]]
        else:
            intro = msg["intro"] + " " if first_turn else ""
        return _reply(state, (prefix + intro + (lead + " " if lead else "") + questions).strip(),
                      "clarify", sources=sources)
    state["pending"] = None
    try:
        card, sources = build_card(slots, state["lang"])
        state["selected"] = card["route"]["id"]
    except FileNotFoundError:
        answer = ("data/ala_archa_sources.json файлы табылган жок." if state["lang"] == "ky"
                  else "Файл data/ala_archa_sources.json не найден.")
        return _reply(state, answer, "error", confidence=None)
    except (OSError, ValueError, KeyError):
        answer = ("План үчүн булактарды текшерүү мүмкүн болгон жок." if state["lang"] == "ky"
                  else "Не удалось проверить источники для плана.")
        return _reply(state, answer, "error", confidence=None)
    t = card["labels"]
    intro = (t["intro_known"].format(route=card["route"]["name"]) if card["known_place"]
             else t["intro_unknown"].format(place=card["place"]))
    reply = _reply(state, prefix + intro, "plan", sources=sources, plan=card_markdown(card),
                   confidence=None)
    reply["card"] = card
    return reply


_ORIENTATION = {
    "ky": ("Ала-Арча жаратылыш паркы Бишкектен болжол менен 40 км алыстыкта. Автоунаа менен 40–50 мүнөттө "
           "жетесиз. Бензин менен жүргөн автоунаалар паркка киргизилбейт, такси же автобус менен барсаңыз болот. "
           "Күндүзкү чыйырлар Альплагерден (болжол менен 2160 м) башталат. Биринчи жолу барсаңыз, "
           "«Сынган жүрөк» аскасына чейинки эң кыска белгиленген чыйыр ылайыктуу. Бир тарапка 1,2 км, гиддин кереги жок."),
    "ru": ("Ала-Арча — природный парк примерно в 40 км от Бишкека, 40–50 минут на машине; "
           "бензиновые машины в парк не пускают, доезжают на такси или автобусе. "
           "Все дневные тропы начинаются от Альплагеря (около 2160 м). Для первого раза подходит "
           "самая короткая маркированная — к скале «Разбитое сердце», 1,2 км в одну сторону, гид не нужен."),
    "en": ("Ala-Archa is a park about 40 km from Bishkek, 40–50 minutes by car; petrol cars are not "
           "allowed in, so people come by taxi or bus. All day trails start at Alplager (about 2,160 m). "
           "For a first visit, the shortest marked trail goes to Broken Heart rock, 1.2 km one way, "
           "no guide needed."),
}
_NOVICE_NOTE = {"ky": "Биринчи жолу барсаңыз, жеңил чыйырдан баштайлы.",
                "ru": "Хорошо, что сказали про опыт — начнём с простого.",
                "en": "Thanks for mentioning your experience — let's keep it simple."}
_ASK_TIME_AND_DAY = {
    "ky": "Канча убактыңыз бар (бир нече саат, жарым күн же толук күн) жана кайсы күнү же айда барасыз?",
    "ru": "Чтобы собрать карточку, скажите: сколько у вас времени (пара часов, полдня, весь день) "
          "и на какой день или месяц планируете?",
    "en": "To build your card, tell me: how much time do you have (a couple of hours, half a day, "
          "a full day) and which day or month?",
}


def _live_reply(state):
    lang = state["lang"]
    park = state["slots"]["location"] in (None, ALA_ARCHA)
    if lang == "ky":
        answer = ("Учурдагы аба ырайын же чыйырдын ачык экенин ырастай албайм. Жүрүш күнүнө карата жаңы "
                  "божомолду караңыз"
                  + (" жана парк кеңсесине чалыңыз (дүйшөмбү–жума 09:00–17:30, +996 312 883 204)." if park
                     else " жана жергиликтүү парктан же маалымат борборунан чыйырдын абалын сураңыз.")
                  + " Жолдо аба ырайы бузулса, ылдый түшүңүз.")
    elif lang == "en":
        answer = ("I have no live data, so I cannot confirm the weather for your day or whether a trail is open. "
                  "Check a fresh forecast for your date"
                  + (" and call the park office (Mon–Fri 09:00–17:30, +996 312 883 204)." if park
                     else " and ask the local park or visitor centre about that trail.")
                  + " On the trail: if the weather turns, head down.")
    else:
        answer = ("Живых данных у меня нет, поэтому погоду на ваш день и открытость тропы подтвердить нельзя. "
                  "Посмотрите свежий прогноз на день выхода"
                  + (" и позвоните в офис парка (пн–пт 09:00–17:30, +996 312 883 204)." if park
                     else " и уточните состояние тропы у местного парка или визит-центра.")
                  + " На тропе: если погода портится — спускайтесь.")
    sources = [guide()["safety"], guide()["trails"]] if park else []
    return _reply(state, answer, "no_answer", sources=sources)


__all__ = ["respond", "new_state", "extract", "build_plan", "build_card", "card_markdown", "card_html",
           "guide", "season"]
