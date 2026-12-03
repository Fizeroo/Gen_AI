"""Expedition model view: forest estimates, audit evidence and one ML+RAG question.

Integrate with ``from expedition_view import render_expeditions`` and call
``render_expeditions()`` inside the page. The view needs only summit.py, the shipped
forest and (optionally) ml_audit_results.json written by ``python ml_audit.py``.
Raw CSVs are never read at runtime.
"""

import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import streamlit as st

from summit import H_MAX, H_MIN, ROLES, SEASONS, predict_success

__all__ = ["render_expeditions"]

ROOT = Path(__file__).resolve().parent
AUDIT_FILE = ROOT / "ml_audit_results.json"
RAG_QUESTION = "Как CDC рекомендует увеличивать высоту ночёвки после 3000 м для акклиматизации?"
CDC_SCOPE = ("https://www.cdc.gov/yellow-book/hcp/environmental-hazards-risks/high-altitude-travel-and-altitude-illness.html",
             "Box 3.5.1 Acclimatization tips")
AUDITED = {"height": 8000, "season": "Spring", "sex": "M", "role": "Climber"}
THIN_AGE = 65
SEASON_RU = {"Spring": "Весна", "Summer": "Лето", "Autumn": "Осень", "Winter": "Зима"}
ROLE_RU = {"Climber": "Восходитель", "Leader": "Руководитель", "Deputy Leader": "Заместитель",
           "Member": "Участник", "Unknown": "Другая роль"}
MODEL_RU = {"shipped_forest": "Лес в приложении", "refit_forest": "Лес, переобученный",
            "logistic_regression": "Логистическая регрессия"}


@st.cache_data(max_entries=4)
def _audit(mtime):
    del mtime  # cache key only
    return json.loads(AUDIT_FILE.read_text(encoding="utf-8"))


def _load_audit():
    if not AUDIT_FILE.is_file():
        return None
    try:
        return _audit(AUDIT_FILE.stat().st_mtime)
    except (OSError, ValueError):
        return None


def _logistic(params, height, season, ages, sex, oxygen, role):
    if not params:
        return None
    nums = np.column_stack([np.full(len(ages), height), ages, np.full(len(ages), int(oxygen))])
    logit = params["intercept"] + ((nums - params["num_mean"]) / params["num_scale"]) @ params["num_coef"]
    for column, value in (("season", season), ("sex", sex), ("expedition_role", role)):
        categories = params["categories"][column]
        if value in categories:
            logit = logit + params["cat_coef"][column][categories.index(value)]
    return 1 / (1 + np.exp(-logit))


@st.cache_data(max_entries=64)
def _curve(height, season, sex, role, params_json):
    ages = np.arange(15, 81)
    frame = pd.DataFrame({
        "age": ages,
        "Лес, с кислородом": [predict_success(height, season, int(a), sex, True, role) for a in ages],
        "Лес, без кислорода": [predict_success(height, season, int(a), sex, False, role) for a in ages],
    })
    params = json.loads(params_json) if params_json else None
    if params:
        frame["Логистическая, с кислородом"] = _logistic(params, height, season, ages, sex, True, role)
        frame["Логистическая, без кислорода"] = _logistic(params, height, season, ages, sex, False, role)
    return frame


def _pct(value):
    return "—" if value is None else f"{round(value * 100):d}%"


def _n(value):
    return f"{value:,}".replace(",", " ")


def _controls():
    with st.container(border=True):
        left, right = st.columns(2)
        height = left.number_input("Высота вершины, м", min_value=H_MIN, max_value=H_MAX,
                                   value=AUDITED["height"], step=50, key="exp_height")
        season = right.segmented_control("Сезон", SEASONS, default=AUDITED["season"],
                                         format_func=SEASON_RU.get, key="exp_season")
        sex = left.segmented_control("Пол в данных экспедиций", ["M", "F"], default="M",
                                     format_func={"M": "Мужской", "F": "Женский"}.get, key="exp_sex")
        role = right.selectbox("Роль в экспедиции", ROLES, index=ROLES.index("Climber"),
                               format_func=ROLE_RU.get, key="exp_role")
        age = st.slider("Возраст для сравнения, лет", 15, 80, 60, key="exp_age")
    return int(height), season or AUDITED["season"], sex or "M", role, int(age)


def _curve_chart(frame, age):
    columns = list(frame.columns[1:])
    series = []
    for name in columns:
        item = {"type": "line", "name": name, "showSymbol": False, "encode": {"x": "age", "y": name}}
        if name.startswith("Логистическая"):
            item["lineStyle"] = {"type": "dashed"}
        series.append(item)
    series[0]["markLine"] = {"symbol": "none", "data": [{"xAxis": age, "name": f"{age} лет"}],
                             "label": {"formatter": "{b}"}}
    series[0]["markArea"] = {"data": [[{"xAxis": THIN_AGE, "name": "мало данных"}, {"xAxis": 80}]],
                             "label": {"position": "top"}}
    st.echarts_chart(
        {
            "legend": {"bottom": 0},
            "grid": {"bottom": 70},
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "dataset": {"source": frame},
            "xAxis": {"type": "value", "min": 15, "max": 80, "name": "Возраст"},
            "yAxis": {"type": "value", "min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
            "series": series,
        },
        height=380,
        alt="Зависимость оценки леса и логистической модели от возраста при фиксированных остальных признаках",
    )


def _reliability_chart(models):
    names = [n for n in ("refit_forest", "logistic_regression") if n in models]
    datasets = [{"source": pd.DataFrame(models[n]["calibration_bins"])[["mean_predicted", "observed", "n"]]}
                for n in names]
    series = [{"type": "line", "name": "Идеальная калибровка", "data": [[0, 0], [1, 1]],
               "showSymbol": False, "lineStyle": {"type": "dashed", "width": 1},
               "tooltip": {"show": False}}]
    series += [{"type": "line", "name": MODEL_RU[n], "datasetIndex": i,
                "encode": {"x": "mean_predicted", "y": "observed", "tooltip": ["n"]}}
               for i, n in enumerate(names)]
    st.echarts_chart(
        {
            "legend": {"bottom": 0},
            "grid": {"bottom": 70},
            "tooltip": {"trigger": "item"},
            "dataset": datasets,
            "xAxis": {"type": "value", "min": 0, "max": 1, "name": "Предсказано",
                      "axisLabel": {"formatter": "percent"}},
            "yAxis": {"type": "value", "min": 0, "max": 1, "name": "Наблюдалось",
                      "axisLabel": {"formatter": "percent"}},
            "series": series,
        },
        height=380,
        alt="Средние оценки моделей и наблюдаемые частоты на отложенных экспедициях",
    )


def _audit_section(audit, profile):
    height, season, sex, role, _ = profile
    split = audit["primary_split"]
    st.markdown("**Проверка на отложенных экспедициях** (группы по экспедициям, 20%, seed 42)")
    st.caption(f"Обучение: {_n(split['train_rows'])} участников / {_n(split['train_expeditions'])} "
               f"экспедиций. Тест: {_n(split['test_rows'])} / {_n(split['test_expeditions'])}. "
               f"Пропущенный возраст заменён медианой обучающей части "
               f"({split['imputed_median_age']:.0f} лет) у {_n(split['test_missing_age'])} тестовых строк.")
    rows = [{"Модель": MODEL_RU[name], "ROC-AUC": m["roc_auc"], "Brier": m["brier"],
             "Brier skill": m["brier_skill_vs_base_rate"], "ECE": m["ece"]}
            for name, m in split["models"].items() if name != "shipped_forest"]
    st.dataframe(pd.DataFrame(rows), hide_index=True,
                 column_config={k: st.column_config.NumberColumn(format="%.3f")
                                for k in ("ROC-AUC", "Brier", "Brier skill", "ECE")})
    st.caption("Меньший Brier или ECE означает меньшую ошибку на этом разбиении. "
               "Сравнение использует модели, заново обученные на одной обучающей части.")
    _reliability_chart(split["models"])

    st.markdown("**Насколько сравнимы реальные участники**")
    if (height, season, sex, role) != tuple(AUDITED.values()):
        st.info("Счётчики ниже относятся только к проверенному профилю: 8000 м, весна, мужчины, "
                "восходители. Для текущих настроек они не пересчитываются.", icon=":material/info:")
    st.caption(audit["cohort_rule"])
    cohort = pd.DataFrame([{
        "Возраст": c["age"], "Кислород": "да" if c["oxygen"] else "нет",
        "Участников": c["rows"], "Экспедиций": c["expeditions"],
        "Наблюдалось": c["observed"],
        "Лес": c["forest"],
    } for c in audit["comparable_cohorts"]])
    st.dataframe(cohort, hide_index=True, column_config={
        "Наблюдалось": st.column_config.NumberColumn(format="percent"),
        "Лес": st.column_config.NumberColumn(format="percent")})
    ages = audit["ages"]
    st.caption(f"Возраст не указан у {ages['missing_age_share']:.0%} участников; "
               f"на восьмитысячниках — у {ages['missing_age_share_8000m']:.0%}. "
               f"Известный возраст от 65 лет: {_n(ages['known_age_ge_65'])} строк, "
               f"от 70: {_n(ages['known_age_ge_70'])}. Участники одной экспедиции разделяют условия.")


def _rag_section(profile, with_oxygen, without_oxygen):
    height = profile[0]
    if st.button("Связать оценку с рекомендацией CDC о высоте ночёвки",
                 icon=":material/search:", key="exp_rag_ask"):
        import rag  # deferred: the view renders without LM Studio
        with st.spinner("Ищем подтверждение в документах…", show_time=True):
            st.session_state.exp_rag = (profile, rag.ask_docs(RAG_QUESTION, "health", source_scope=CDC_SCOPE))
    saved = st.session_state.get("exp_rag")
    if not saved or saved[0] != profile:
        return
    result = saved[1]
    with st.chat_message("assistant"):
        if result["status"] == "ok":
            st.markdown(f"Для профиля на **{height} м** в **{profile[-1]} лет** лес даёт около **{_pct(with_oxygen)}** "
                        f"с кислородом и **{_pct(without_oxygen)}** без. При планировании реального подъёма "
                        "учитывайте отдельный параметр, которого нет в модели, — темп набора высоты ночёвки.\n\n"
                        f"{result['answer']}")
            for source in result["sources"]:
                with st.expander(source["title"]):
                    st.text(source["excerpt"])
                    if urlsplit(source["url"]).scheme in {"http", "https"}:
                        st.link_button("Открыть источник", source["url"])
        elif result["status"] == "no_answer":
            st.info("В документах не найдено подтверждение для ответа.")
        else:
            st.warning("Сервис ответов по документам временно недоступен.")


def render_expeditions():
    """Render the expedition model comparison and audit section."""
    st.subheader("Экспедиционная модель: оценка и проверка")
    st.caption("Исторические данные Гималаев. Оценка не учитывает подготовку, погоду и маршрут "
               "и не проверена для Тянь-Шаня.")
    profile = _controls()
    height, season, sex, role, age = profile
    audit = _load_audit()
    params = audit.get("logistic_regression_params") if audit else None
    frame = _curve(height, season, sex, role, json.dumps(params) if params else "")
    row = frame.loc[frame.age == age].iloc[0]
    with_o2, without_o2 = row["Лес, с кислородом"], row["Лес, без кислорода"]
    with st.container(horizontal=True):
        st.metric("С кислородом", f"≈{_pct(with_o2)}", border=True)
        st.metric("Без кислорода", f"≈{_pct(without_o2)}", border=True)
        if params:
            st.metric("Логистическая, с / без", f"≈{_pct(row['Логистическая, с кислородом'])} / "
                      f"{_pct(row['Логистическая, без кислорода'])}", border=True)
    comparison_age = st.slider("Второй возраст, лет", 15, 80, 70, key="exp_comparison_age")
    if max(age, comparison_age) >= THIN_AGE:
        st.info(f"В данных мало участников от {THIN_AGE} лет. Смотрите размер похожей группы.",
                icon=":material/info:")
    other = frame.loc[frame.age == comparison_age].iloc[0]
    st.table([
        {"Возраст": age, "С кислородом": _pct(with_o2), "Без кислорода": _pct(without_o2)},
        {"Возраст": comparison_age, "С кислородом": _pct(other["Лес, с кислородом"]),
         "Без кислорода": _pct(other["Лес, без кислорода"])},
    ])
    st.caption("Лес переключается между листьями деревьев при изменении возраста. Изгибы кривой "
               "показывают реакцию модели на признаки. Проценты округлены до целых. "
               "Логистическая кривая показывает, как ответ меняется при выборе другой модели.")
    _curve_chart(frame, age)
    if audit:
        _audit_section(audit, profile)
    else:
        st.info("Файл проверки ml_audit_results.json не найден. Запустите `python ml_audit.py` "
                "с CSV в data/, чтобы увидеть калибровку и сравнимые группы.",
                icon=":material/info:")
    _rag_section(profile, with_o2, without_o2)
