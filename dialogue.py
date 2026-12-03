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
    r"\bqr\b|price|\bfees?\b|ticket|\bcosts?\b|\bpay|budget|бюджет|дешев|\bдорого\b", re.IGNORECASE)


def _today():
    return date.today()


# ---------------------------------------------------------------- slot extraction
_NUM = {"один": 1, "одна": 1, "два": 2, "две": 2, "пару": 2, "пара": 2, "три": 3, "четыре": 4,
        "пять": 5, "шесть": 6, "one": 1, "a": 1, "two": 2, "couple of": 2, "a couple of": 2,
        "three": 3, "four": 4, "five": 5, "six": 6}
_NUMBER = r"\b(\d+|один|одна|два|две|пару|пара|три|четыре|пять|шесть|one|two|a couple of|couple of|three|four|five|six)"
_DURATION = [
    (re.compile(_NUMBER + r"[\s-]*(?:час(?:а|ов)?|ч\b|hours?|hrs?\b|h\b)", re.I), "h"),
    (re.compile(_NUMBER + r"[\s-]*(?:дн(?:я|ей)|день|сут(?:ки|ок)|days?\b)", re.I), "d"),
    (re.compile(r"пол[\s-]*дня|half[\s-]*(?:a[\s-]*)?day", re.I), "half_day"),
    (re.compile(r"(?:на|один|целый|весь)\s+день|однодневн|day[\s-]*trip|full[\s-]*day|whole day", re.I), "1d"),
    (re.compile(r"с\s+ночёвк|с\s+ночевк|overnight", re.I), "2d"),
]
_MONTHS = [
    ("january", r"январ|january"), ("february", r"феврал|february"), ("march", r"\bмарт|march"),
    ("april", r"апрел|april"), ("may", r"\bма[йяе]\b|майск|\bin may\b|\bmay \d"), ("june", r"июн|june"),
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
_SEASON_OF_MONTH = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                    6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
_MONTH_NUMBER = {name: n for n, (name, _) in enumerate(_MONTHS, 1)}
_EXPERIENCE = [
    ("some", r"не новичок|not (?:a )?(?:beginner|novice)|немного опыт|небольшой опыт|"
             r"несколько раз|some experience|a few hikes|a little experience"),
    ("novice", r"новичок|новичк|впервые|первый раз|первый поход|без опыта|нет опыта|опыта нет|"
               r"никогда не ходил|биринчи жолу|тажрыйбам жок|beginner|novice|first[\s-]time|first hike|never hiked|no experience"),
    ("experienced", r"опытн|большой опыт|experienced|lots of experience"),
]
_COMPANIONS = [
    ("parents", r"родител|с мамой|с папой|parents|with my mother|with my father"),
    ("children", r"с детьми|с ребенком|с ребёнком|с сыном|с дочк|с дочерью|\bдетьми\b|\bдетей\b|"
                 r"\bреб[её]нка\b|балдар(?:ым)?\s+менен|\bkids?\b|children|my son|my daughter"),
    ("partner", r"с женой|с мужем|с девушкой|с парнем|вдвоём|вдвоем|with my (?:wife|husband|partner|girlfriend|boyfriend)"),
    ("friends", r"с друз|с другом|с подруг|friends?\b"),
    ("group", r"группой|в группе|компанией|\bgroup\b"),
    ("dog", r"собак|\bdog\b"),
    ("solo", r"\bодин(?!\s+(?:день|час|раз))\b|\bодна\b|в одиночку|\bсама?\b|\balone\b|\bsolo\b|by myself|on my own"),
]
# Bare short replies are only meaningful as answers to the pending clarification.
_PENDING_REPLIES = {
    "experience": [("some", r"да|yes|есть|немного|a little|some"), ("novice", r"нет|no|none|нету|никакого"),
                   ("experienced", r"большой|много|a lot|lots")],
    "companions": [("solo", r"нет|никто|no|nobody|no one|none")],
    "when": [("unknown", r"не знаю|любое|неважно|don'?t know|any ?time|whenever|not sure")],
}
_DONT_KNOW = re.compile(r"\W*(?:не знаю|не уверен\w*|любое|неважно|нет|don'?t know|not sure|any|no)\W*", re.I)
_PREFERENCES = [
    ("waterfall", r"водопад|waterfall"), ("glacier", r"ледник|glacier"), ("lake", r"озер|озёр|lake"),
    ("cable_car", r"канатн|cable car|chairlift"), ("food", r"кафе|поесть|\bеда\b|\bfood\b|\bcafe\b|\beat\b"),
    ("quiet", r"без толп|тихо|спокойн|quiet|no crowds"), ("photo", r"фото|photo"),
    ("cost", PAYMENT.pattern),
]
_LOCATIONS = [
    (ALA_ARCHA, r"ала[\s-]?арч|ala[\s-]?arch|alaarch"),
    ("Ала-Куль", r"ала[\s-]?кул|ala[\s-]?kul"), ("Каракол", r"каракол|karakol"),
    ("Иссык-Куль", r"иссык|issyk"), ("Сон-Куль", r"сон[\s-]?кул|son[\s-]?kul"),
    ("Сары-Челек", r"сары[\s-]?челек|sary[\s-]?chelek"), ("Джети-Огуз", r"джети|jeti|djeti"),
    ("Алтын-Арашан", r"алтын[\s-]?араш|altyn[\s-]?arash"), ("Чон-Кемин", r"чон[\s-]?кемин|chon[\s-]?kemin"),
    ("Кель-Суу", r"кель[\s-]?суу|kel[\s-]?suu"),
]
_RESET = re.compile(r"^\s*(?:сброс|сбросить|начать заново|начнём заново|начнем заново|заново|reset|start over)\b", re.I)
_QUESTION = re.compile(
    r"\?|^\s*(?:сколько|можно ли|нужно ли|нужен ли|нужна ли|нужны ли|где|как|что|когда|какие|какой|какая|"
    r"есть ли|почему|how|what|where|can|do|does|is|are|should|when|which|why)\b", re.I)
_PLAN = re.compile(
    r"план|поход|сходить|пойти|погулять|прогул|трек|хайк|собира|хочу в горы|plan|hik(?:e|ing)|trek|"
    r"itinerary|day out|go to|тоого чык|жөө жүр|кыдыр", re.I)
_GREETING = re.compile(r"^\s*(?:привет|здравствуй\w*|добрый \w+|hi|hello|hey)\W*$", re.I)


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
    kyrgyz_hours = re.search(r"(бир|эки|үч|төрт|беш|\d+)\s+саат", text, re.I)
    if kyrgyz_hours:
        value = kyrgyz_hours.group(1).casefold()
        count = int(value) if value.isdigit() else dict(бир=1, эки=2, үч=3, төрт=4, беш=5)[value]
        if 0 < count <= 30:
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
    if state.get("lang") in {"ru", "en"}:
        clean["lang"] = state["lang"]
    clean["selected"] = state.get("selected") if state.get("selected") == "short_walk" else None
    return clean


def _missing(slots):
    return [slot for slot in REQUIRED if not slots[slot]]


def _lang(text, previous):
    latin = len(re.findall(r"[a-zA-Z]", text))
    cyrillic = len(re.findall(r"[а-яА-ЯёЁ]", text))
    return "en" if latin > cyrillic else "ru" if cyrillic > latin else previous


# ---------------------------------------------------------------- wording
_LABELS = {
    "ru": {"location": "место", "duration": "продолжительность", "when": "когда", "experience": "опыт",
           "companions": "компания", "preferences": "пожелания"},
    "en": {"location": "location", "duration": "duration", "when": "when", "experience": "experience",
           "companions": "companions", "preferences": "preferences"},
}
_ASK = {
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
           ALA_ARCHA: "Ala-Archa"},
}


def _value(value, lang):
    if isinstance(value, list):
        return ", ".join(_value(v, lang) for v in value) or "—"
    if value is None:
        return "—"
    match = re.fullmatch(r"(\d+)([hd])", value)
    if match:
        n, unit = int(match.group(1)), match.group(2)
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


def build_plan(slots, lang="ru"):
    known = slots["location"] == ALA_ARCHA
    winter = season(slots["when"]) == "winter"
    family = any(item in slots["companions"] for item in ("parents", "children"))
    where = _value(slots["location"], lang)
    duration = _value(slots["duration"], lang)
    when = _value(slots["when"], lang)
    details = " · ".join(_value(slots[key], lang)
                         for key in ("experience", "companions", "preferences") if slots[key])
    if lang == "en":
        goal = ("Consider the short marked walk from Alplager toward Broken Heart rock."
                if known else "Ask the local visitor centre for a short marked out-and-back walk.")
        checks = "Confirm trail access, the latest forecast, turnaround point and transport. Check whether your time includes travel."
        if not known:
            checks += " The sources do not establish a specific route for this place."
        if winter:
            checks += " Ask specifically about snow and ice."
        if family:
            checks += " Plan the pace and breaks around the whole group."
        heading, pack_heading, check_heading = "Hike plan", "Pack", "Check before leaving"
        pack = "Water, a warm layer, sun protection and shoes suitable for trail walking."
    else:
        goal = ("Рассмотрите короткую прогулку от Альплагеря к скале «Разбитое сердце». "
                "Если времени или сил мало, развернитесь раньше."
                if known else "Уточните у местного визит-центра короткую маркированную прогулку туда и обратно.")
        checks = ("Подтвердите доступ к тропе и обратный транспорт. Посмотрите свежий прогноз. "
                  "Уточните, входит ли дорога в отведённое время.")
        if not known:
            checks += " В источниках нет подтверждённого маршрута для этого места."
        if winter:
            checks += " Отдельно спросите про снег и лёд."
        if family:
            checks += " Согласуйте темп и остановки со всей компанией."
        heading, pack_heading, check_heading = "Карточка похода", "Взять с собой", "Проверить перед выездом"
        pack = "Вода, тёплый слой, защита от солнца и обувь для ходьбы по тропе."
    sources = [guide()["trails"], guide()["visit"]] if known else []
    title = f"### {heading} · {where}"
    card = f"{title}\n\n**{duration} · {when}**\n\n"
    if details:
        card += details + "\n\n"
    card += goal + "\n\n"
    card += f"**{pack_heading}**\n\n{pack}\n\n**{check_heading}**\n\n{checks}"
    if sources:
        card += "\n\n" + " · ".join(f"[{item['title']}]({item['url']})" for item in sources)
    return card, sources


# ---------------------------------------------------------------- direct questions
_PAY_METHOD = re.compile(r"как\s+(?:там\s+)?(?:оплат|оплач|плат)|принима\w*\s+налич|"
                         r"можно ли\s+(?:оплат|карт)|налич\w*.*(?:плат|вход)|how\s+.*\bpay\b|cash or card", re.I)
_ENTRY_PRICE = re.compile(r"сколько стоит вход|how much.*(?:entry|entrance)", re.I)
_LIVE = re.compile(r"прогноз|погод\w*.*(?:сегодня|завтра|на следующ)|"
                   r"(?:троп\w*|маршрут\w*).*(?:открыт|закрыт|сегодня)|"
                   r"weather.*(?:today|tomorrow|next)|forecast|trail.*(?:open|closed)", re.I)
_VAGUE = re.compile(r"^(?:ну как там|что мне делать|помоги|any advice|help me)[?! .]*$", re.I)
_NARROW = re.compile(r"что взять|как оплат|как добрат|как доех|сколько стоит|кафе\s+барбы|есть ли.*кафе|"
                     r"what (?:should i|to) (?:bring|pack)|how (?:do i|to) (?:pay|get)", re.I)
_BROAD = re.compile(r"спланир|состав\w*.*план|перв\w*.*поход|как.*впервые|"
                    r"plan\b|itinerary|first.*hike", re.I)


def _ask(text, state, ask_docs):
    started = perf_counter()
    routing = classify(text)
    timings = {"classification": perf_counter() - started}
    question = text.strip()
    location = state["slots"]["location"]
    scoped = _PAY_METHOD.search(question) and location in (None, ALA_ARCHA)
    if scoped:
        context = ("Ala-Archa park entry; answer from the published visitor guidance"
                   if state["lang"] == "en" else "вход в парк Ала-Арча; по опубликованной памятке")
        question = f"{question} ({context})"
    elif location and location.casefold() not in question.casefold():
        question += f" ({location})"
    price_snapshot = _ENTRY_PRICE.search(text) and (location == ALA_ARCHA or ALA_ARCHA in question)
    if price_snapshot:
        question += (" (published price snapshot)" if state["lang"] == "en"
                     else " (по сохранённой памятке)")
    trace = []
    kwargs = {"trace": trace, "timings": timings}
    if scoped:
        kwargs["passages"] = [guide()["entry"]]
    topic = "permits" if scoped else routing["topic"]
    result = ask_docs(question, topic, **kwargs)
    answer = result.get("answer", "")
    if scoped and not location and answer and result.get("status") == "ok":
        prefix = "For Ala-Archa, " if state["lang"] == "en" else "Если речь об Ала-Арче, "
        answer = prefix + answer[0].lower() + answer[1:]
    if price_snapshot and answer and result.get("status") == "ok":
        answer += (" Verify the current price with the park." if state["lang"] == "en"
                   else " Перед поездкой проверьте действующую цену у парка.")
    return {**result, "answer": answer, "plan": "", **routing, "topic": topic,
            "classified_topic": routing["topic"],
            "timings": {key: round(value, 3) for key, value in timings.items()},
            "retrieval": [{key: item[key] for key in ("title", "url", "cosine")} for item in trace]}


# ---------------------------------------------------------------- main entry point
_MSG = {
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
    pending = state["pending"]
    if pending and pending not in found and len(text.split()) <= 4 and "?" not in text:
        reply = text.strip(" .!,")
        for value, pattern in _PENDING_REPLIES.get(pending, ()):
            if re.fullmatch(rf"(?:{pattern})", reply, re.I):
                found[pending] = value
                break
        else:
            if pending == "location" and not _DONT_KNOW.fullmatch(text) and not found:
                found["location"] = reply[:80]
    is_question = bool(_QUESTION.search(text))
    plan_intent = bool(_PLAN.search(text) and (not is_question or _BROAD.search(text))
                       and not _NARROW.search(text))
    if _LIVE.search(text):
        return _reply(state, ("I cannot verify current weather or trail access. Check the forecast for "
                              "your date and ask the park about that specific trail."
                              if state["lang"] == "en" else
                              "Текущую погоду и доступ к тропе по этим материалам подтвердить нельзя. "
                              "Проверьте свежий прогноз и уточните состояние конкретной тропы у парка."),
                      "no_answer")
    if _VAGUE.fullmatch(text):
        return _reply(state, _ASK[state["lang"]]["location"], "clarify")
    old_location = state["slots"]["location"]
    if found.get("location") and old_location and found["location"] != old_location:
        alternative = re.search(r"может лучше|всё-таки|все-таки|instead|what about", text, re.I)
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
        questions = " ".join(_ASK[lang][slot] for slot in missing[:2])
        lead = msg["need"] if len(missing) > 1 else ""
        sources = []
        if slots["location"] == ALA_ARCHA and (first_turn or "location" in updated):
            intro = ("For a first visit, consider a short walk starting at Alplager. " if lang == "en"
                     else "Для первого визита в Ала-Арчу рассмотрите короткую прогулку от Альплагеря. ")
            sources = [guide()["trails"]]
        else:
            intro = msg["intro"] + " " if first_turn else ""
        return _reply(state, (prefix + intro + (lead + " " if lead else "") + questions).strip(),
                      "clarify", sources=sources)
    state["pending"] = None
    try:
        plan, sources = build_plan(slots, state["lang"])
        state["selected"] = "short_walk" if slots["location"] == ALA_ARCHA else None
    except FileNotFoundError:
        return _reply(state, "Корпус не установлен. Распакуйте RAG_project.zip по инструкции в README.",
                      "error", confidence=None)
    except (OSError, ValueError, KeyError):
        return _reply(state, "Не удалось проверить источники для плана.", "error", confidence=None)
    intro = "Here is a plan to check before you go." if state["lang"] == "en" else "Собрал карточку похода."
    return _reply(state, prefix + intro, "plan",
                  sources=sources, plan=plan, confidence=None)


__all__ = ["respond", "new_state", "extract", "build_plan", "guide", "season"]
