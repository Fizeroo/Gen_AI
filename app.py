"""Local Streamlit interface for planning hikes and comparing expeditions."""
from urllib.parse import urlsplit

import streamlit as st

from classifier import TOPIC_LABELS
from dialogue import respond

HIKE = "Мой первый поход"
EXPEDITIONS = "Сравнить исторические экспедиции"
SYSTEM = "Как работает система"


def render_sources(sources, answer):
    if not sources:
        return
    by_url = {}
    for source in sources:
        if urlsplit(source["url"]).scheme in {"https", "http"}:
            by_url.setdefault(source["url"], []).append(source)
    if not by_url:
        return
    with st.expander("Источники"):
        for url, passages in by_url.items():
            st.link_button(passages[0]["title"], url)
            for excerpt in dict.fromkeys(passage["excerpt"] for passage in passages):
                if " ".join(excerpt.split()) != " ".join(answer.split()):
                    st.text(excerpt)


def render_reply(reply):
    with st.chat_message("assistant"):
        answer = reply.get("answer", "")
        if answer:
            st.write(answer)
        plan = reply.get("plan")
        if plan:
            with st.container(border=True):
                st.markdown(plan)
        render_sources(reply.get("sources", []), answer)


def render_download(messages):
    if not messages:
        return
    keys = ("location", "duration", "when", "experience", "companions")
    current = messages[-1][1]["state"].get("slots", {})
    for _, reply in reversed(messages):
        previous = reply["state"].get("slots", {})
        if reply.get("plan") and all(current.get(key) == previous.get(key) for key in keys):
            st.download_button("Скачать план", reply["plan"], file_name="tian-shan-plan.md",
                               mime="text/markdown", key="download_hike", on_click="ignore")
            return


def clear_hike():
    st.session_state.pop("hike_dialogue", None)
    st.session_state.pop("hike_messages", None)


def hike_view():
    st.title(HIKE)
    st.write("Соберите план прогулки в Кыргызстане. Расскажите, куда хотите пойти, или задайте один вопрос о парке и маршруте.")
    messages = st.session_state.setdefault("hike_messages", [])
    prompt = st.chat_input("Куда хотите пойти?", max_chars=1000, key="hike_question",
                           submit_mode="disable")
    if not messages:
        st.caption("Например, «Хочу впервые сходить в Ала-Арчу» или «Как там оплачивается вход?»")
    if messages or prompt:
        st.button("Начать заново", icon=":material/restart_alt:", on_click=clear_hike)
    for question, reply in messages:
        with st.chat_message("user"):
            st.write(question)
        render_reply(reply)
    if prompt and prompt.strip():
        question = prompt.strip()
        with st.chat_message("user"):
            st.write(question)
        with st.spinner("Подбираю сведения для вашего вопроса…", show_time=True):
            reply = respond(question, st.session_state.get("hike_dialogue"))
        st.session_state.hike_dialogue = reply["state"]
        messages.append((question, reply))
        render_reply(reply)
    render_download(messages)


def system_view():
    st.title(SYSTEM)
    st.write("Классификатор TF-IDF и логистической регрессии подсказывает тему поиска. "
             "LM Studio локально строит эмбеддинги и формулирует ответы по корпусу. "
             "Исследовательская модель работает с записями исторических гималайских экспедиций.")
    for question, reply in st.session_state.get("hike_messages", []):
        with st.expander(question):
            topic = TOPIC_LABELS.get(reply.get("topic"), "Все темы")
            confidence = reply.get("confidence")
            st.write(f"{topic} · уверенность {confidence:.0%}" if confidence is not None
                     else "Уточнение или локальный план")
            st.json({key: reply[key] for key in
                     ("status", "classified_topic", "state", "timings", "retrieval") if key in reply})
    st.caption("Разбор экспериментов, наборы вопросов и параметры запуска находятся в README.")


def main():
    st.set_page_config(page_title="Tian Shan Trail Assistant", page_icon="⛰️")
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
