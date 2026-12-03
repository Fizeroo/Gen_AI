"""Local Streamlit interface for planning hikes and comparing expeditions."""
import os
import threading
from time import perf_counter
from urllib.parse import urlsplit
import uuid

import streamlit as st

from classifier import TOPIC_LABELS
from dialogue import card_html, card_markdown, respond

HIKE = "Мой первый поход"
EXPEDITIONS = "Сравнить исторические экспедиции"
SYSTEM = "Как работает система"
SUGGESTIONS = {
    ":material/hiking: Первый раз в Ала-Арчу": "Я хочу пойти в горы в Ала-Арчу, но я новичок и ничего не знаю",
    ":material/payments: Как оплачивается вход?": "Как оплачивается вход в Ала-Арчу?",
    ":material/directions_bus: Как добраться?": "Как добраться до Ала-Арчи из Бишкека?",
    ":material/backpack: Что взять с собой?": "Что взять с собой в Ала-Арчу?",
}


@st.cache_resource
def start_warm_up():
    """Load the classifier and the corpus index in the background, once per server process."""
    if os.getenv("TIAN_SHAN_NO_WARMUP"):
        return None

    def work():
        from classifier import classify
        import rag

        classify("прогрев")
        rag.warm_up()

    thread = threading.Thread(target=work, name="warm-up", daemon=True)
    thread.start()
    return thread


def render_sources(sources):
    pages = {}
    for source in sources:
        if urlsplit(source["url"]).scheme in {"https", "http"}:
            pages.setdefault(source["url"], source)
    if not pages:
        return
    with st.expander(f"Источники · {len(pages)}", icon=":material/menu_book:"):
        for url, source in pages.items():
            st.markdown(f"**[{source['title']}]({url})**")
            if source.get("excerpt"):
                st.caption(source["excerpt"])


def render_card(card, key):
    t = card["labels"]
    with st.container(border=True):
        st.subheader(f"{card['heading']} · {card['place']}", anchor=False)
        with st.container(horizontal=True, gap="small"):
            st.badge(card["duration"], icon=":material/schedule:", color="blue")
            st.badge(card["date"], icon=":material/event:", color="violet")
            if card.get("season"):
                st.badge(card["season"], icon=":material/thermostat:", color="gray")
            for person in card["people"]:
                st.badge(person, icon=":material/group:", color="green")
        route = card["route"]
        level = f" · {route['level']}" if route["level"] else ""
        st.markdown(f"#### :material/flag: {t['goal']}: {route['name']}{level}")
        if route["facts"]:
            st.markdown(f":primary[{route['facts']}]")
        st.write(route["why"])
        if card.get("alternative"):
            alt = card["alternative"]
            with st.container(border=True):
                st.markdown(f"**{t['compare']}: {alt['name']}** · {alt['level']}")
                st.caption(f"{alt['facts']}. {alt['fit']}")
        left, right = st.columns(2)
        with left:
            st.markdown(f"**:material/timeline: {t['timeline']}**")
            st.markdown("\n".join(f"{n}. {item}" for n, item in enumerate(card["timeline"], 1)))
            st.markdown(f"**:material/backpack: {t['pack_title']}**")
            st.markdown("\n".join(f"- {item}" for item in card["pack"]))
        with right:
            st.markdown(f"**:material/checklist: {t['checks']}**")
            st.markdown("\n".join(f"- {item}" for item in card["checks"]))
        if card["missing"]:
            st.warning("\n".join(f"- {item}" for item in card["missing"]), title=t["missing"],
                       icon=":material/help:")
        if card["sources"]:
            st.caption(t["sources"] + ": " + " · ".join(f"[{s['title']}]({s['url']})" for s in card["sources"]))
        with st.container(horizontal=True):
            st.download_button("Скачать для печати (HTML)" if card["lang"] == "ru" else "Download printable (HTML)",
                               card_html(card), file_name="tian-shan-hike-card.html", mime="text/html",
                               icon=":material/print:", key=f"html_{key}", on_click="ignore", type="primary")
            st.download_button("Markdown", card_markdown(card), file_name="tian-shan-hike-card.md",
                               mime="text/markdown", icon=":material/download:", key=f"md_{key}",
                               on_click="ignore")


def render_reply(reply, key):
    with st.chat_message("assistant", avatar=":material/landscape:"):
        status = reply.get("status")
        answer = reply.get("answer", "")
        if answer:
            if status == "ok":
                st.badge("Ответ по документу", icon=":material/verified:", color="green")
            elif status == "no_answer":
                st.badge("Нет подтверждения", icon=":material/info:", color="orange")
            elif status == "error":
                st.badge("Сервис недоступен", icon=":material/error:", color="red")
            st.markdown(answer)
        if reply.get("card"):
            render_card(reply["card"], key)
            return  # the card already lists its sources
        render_sources(reply.get("sources", []))


def clear_hike():
    for name in ("hike_dialogue", "hike_messages", "hike_suggestion"):
        st.session_state.pop(name, None)


def hike_view():
    st.title(HIKE, anchor=False)
    st.markdown("Расскажите обычными словами, куда и когда хотите пойти. Я задам одно-два уточнения "
                "и соберу карточку похода с маршрутом, временем и проверками. "
                "Можно и просто спросить — например, про вход или дорогу.")
    messages = st.session_state.setdefault("hike_messages", [])
    prompt = st.chat_input("Например: хочу в Ала-Арчу на пару часов в субботу", max_chars=1000,
                           key="hike_question", submit_mode="disable")
    if not messages:
        slot = st.empty()
        picked = slot.pills("С чего начать", list(SUGGESTIONS), label_visibility="collapsed",
                            key="hike_suggestion")
        if picked and not prompt:
            prompt = SUGGESTIONS[picked]
        if prompt:
            slot.empty()
    for message in messages:
        with st.chat_message("user"):
            st.markdown(message["question"])
        render_reply(message["reply"], message["id"])
    if prompt and prompt.strip():
        question = prompt.strip()
        with st.chat_message("user"):
            st.markdown(question)
        started = perf_counter()
        with st.spinner("Сверяюсь с материалами…", show_time=True):
            reply = respond(question, st.session_state.get("hike_dialogue"))
        reply["wall_seconds"] = round(perf_counter() - started, 3)
        st.session_state.hike_dialogue = reply["state"]
        message = {"id": uuid.uuid4().hex, "question": question, "reply": reply}
        messages.append(message)
        render_reply(reply, message["id"])
    if messages:
        st.button("Начать заново", icon=":material/restart_alt:", on_click=clear_hike, type="tertiary")


def system_view():
    st.title(SYSTEM, anchor=False)
    st.markdown(
        "- **Диалог и карточка** — правила извлекают место, время, дату, опыт и компанию и хранят их "
        "между сообщениями. Карточка собирается локально из проверенных страниц парка "
        "(`data/ala_archa_sources.json`) без вызова модели.\n"
        "- **Классификатор** TF-IDF + логистическая регрессия подсказывает тему для поиска.\n"
        "- **RAG** — локальные эмбеддинги и генерация в LM Studio на 127.0.0.1, затем проверка, "
        "что цитаты подтверждают ответ. Узкие вопросы об Ала-Арче сначала ищутся в страницах парка.\n"
        "- **Экспедиционная модель** — исторические данные Гималаев; см. соседний раздел.")
    messages = st.session_state.get("hike_messages", [])
    if not messages:
        st.caption("Задайте вопрос в разделе «Мой первый поход», чтобы увидеть тему, время этапов "
                   "и найденные фрагменты.")
        return
    rows = []
    for message in messages:
        reply = message["reply"]
        timings = reply.get("timings") or {}
        rows.append({"Сообщение": message["question"][:60], "Статус": reply.get("status"),
                     "Тема": TOPIC_LABELS.get(reply.get("topic"), "—"),
                     "Уверенность": reply.get("confidence"),
                     "Всего, с": reply.get("wall_seconds"),
                     "Генерация, с": timings.get("generation"),
                     "Проверка, с": timings.get("verification")})
    st.dataframe(rows, hide_index=True, column_config={
        "Уверенность": st.column_config.NumberColumn(format="percent")})
    for message in messages:
        reply = message["reply"]
        with st.expander(message["question"][:80]):
            st.json({key: reply[key] for key in
                     ("status", "classified_topic", "state", "timings", "retrieval") if key in reply})


def main():
    st.set_page_config(page_title="Tian Shan Trail Assistant", page_icon=":material/landscape:")
    start_warm_up()
    st.caption("Tian Shan Trail Assistant")
    section = st.segmented_control(
        "Раздел", [HIKE, EXPEDITIONS, SYSTEM], default=HIKE,
        key="section", label_visibility="collapsed", wrap=True,
    )
    if section == EXPEDITIONS:
        from expedition_view import render_expeditions

        render_expeditions()
    elif section == SYSTEM:
        system_view()
    else:
        hike_view()


if __name__ == "__main__":
    main()
