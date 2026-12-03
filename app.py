"""Local Streamlit interface for the Tian Shan Trail Assistant."""

from urllib.parse import urlsplit

import streamlit as st

from classifier import TOPIC_LABELS, classify
from rag import ask_docs
from summit import ROLES, explain_prediction, predict_success

SEASONS = {"Spring": "Весна", "Summer": "Лето", "Autumn": "Осень", "Winter": "Зима"}
DEMO_QUESTION = "На какой высоте ночёвки CDC отмечает риск горной болезни у неакклиматизированных людей?"


def profile_form():
    with st.form("profile"):
        left, right = st.columns(2)
        height = left.number_input("Высота вершины, м", value=8000, step=1, key="height")
        season = right.selectbox("Сезон", SEASONS, format_func=SEASONS.get)
        age = left.number_input("Возраст, лет", value=35, step=1, key="age")
        sex = right.selectbox("Пол в данных экспедиций", ["M", "F"],
                              format_func={"M": "Мужской", "F": "Женский"}.get)
        roles = list(ROLES)
        role = left.selectbox("Роль в экспедиции", roles, index=roles.index("Climber"),
                              format_func={"Climber": "Восходитель", "Leader": "Руководитель",
                                           "Deputy Leader": "Заместитель", "Member": "Участник",
                                           "Unknown": "Другая роль"}.get)
        oxygen = right.checkbox("Планирую использовать кислород", value=True)
        st.caption("Модель принимает высоты 5407–8850 м и возраст 15–80 лет.")
        submitted = st.form_submit_button("Рассчитать", type="primary")
    if submitted:
        profile = (height, season, age, sex, oxygen, role)
        try:
            probability = predict_success(*profile)
            explanation = explain_prediction(*profile)
        except ValueError as exc:
            st.session_state.pop("prediction", None)
            st.error(str(exc))
        else:
            st.session_state.prediction = (profile, probability, explanation)


def render_answer(item):
    with st.chat_message("assistant"):
        prediction = item.get("prediction")
        if prediction:
            profile, probability, _ = prediction
            height = profile[0]
            oxygen = "с кислородом" if profile[4] else "без кислорода"
            st.markdown(
                f"Для сохранённого профиля на **{height} м**, {oxygen}, "
                f"модель по гималайским экспедициям оценивает достижение вершины "
                f"в **{probability:.1%}**. Для планирования этого восхождения "
                "сверьте свой вопрос с приведённым ниже материалом."
            )
        result = item["result"]
        if result["status"] == "ok":
            st.text(result["answer"])
            for source in result["sources"]:
                with st.expander(source["title"]):
                    st.text(source["excerpt"])
                    if urlsplit(source["url"]).scheme in {"http", "https"}:
                        st.link_button("Открыть источник", source["url"])
        elif result["status"] == "no_answer":
            st.info("В материалах не найдено подтверждение для ответа на этот вопрос.")
        else:
            st.warning("Сервис ответов по документам временно недоступен.")
            if result.get("answer"):
                with st.expander("Технические сведения"):
                    st.text(result["answer"])
        routing = item["routing"]
        topic = TOPIC_LABELS.get(routing["topic"], "Поиск по всем темам")
        st.caption(f"{topic} · оценка классификатора {routing['confidence']:.0%}")


def main():
    st.set_page_config(page_title="Tian Shan Trail Assistant", page_icon="⛰️")
    st.title("Tian Shan Trail Assistant")
    st.caption("Справочник по походам в Кыргызстане и оценка достижения вершины")
    st.subheader("Профиль восхождения")
    profile_form()
    prediction = st.session_state.get("prediction")
    if prediction:
        _, probability, explanation = prediction
        st.metric("Оценка достижения вершины", f"{probability:.1%}")
        with st.expander("Как меняется оценка", expanded=True):
            for line in explanation:
                st.write(line)
    st.subheader("Вопрос по маршруту или подготовке")
    st.caption("Можно спросить без профиля. Русский, English и частичная поддержка кыргызского.")
    include = st.checkbox("Включить сохранённый прогноз в ответ", value=False,
                          disabled=not prediction, key="include_prediction")
    demo = st.button("Спросить о риске высоты") if prediction else False
    messages = st.session_state.setdefault("messages", [])
    for item in messages:
        with st.chat_message("user"):
            st.text(item["question"])
        render_answer(item)
    entered = st.chat_input("Ваш вопрос", max_chars=1000, key="question", submit_mode="disable")
    question = DEMO_QUESTION if demo else (entered or "").strip()
    if not question:
        return
    with st.chat_message("user"):
        st.text(question)
    with st.spinner("Ищем подтверждение в документах…", show_time=True):
        routing = classify(question)
        result = ask_docs(question, routing["topic"])
    item = {"question": question, "routing": routing, "result": result,
            "prediction": prediction if demo or include else None}
    messages.append(item)
    render_answer(item)


if __name__ == "__main__":
    main()
