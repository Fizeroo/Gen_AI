"""Expedition model view: calibrated estimate, forest comparison, data support and one ML+RAG reply.

Integrate with ``from expedition_view import render_expeditions`` and call
``render_expeditions()`` inside the page. The view reads summit.py, the shipped forest,
models/summit_smooth.json (``python ml_smooth.py``) and optionally ml_audit_results.json
(``python ml_audit.py``). Raw CSVs are never read at runtime.
"""

import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import streamlit as st

from summit import H_MAX, H_MIN, ROLES, SEASONS, predict_success
from summit_smooth import smooth_report, smooth_success

__all__ = ["render_expeditions"]

ROOT = Path(__file__).resolve().parent
AUDIT_FILE = ROOT / "ml_audit_results.json"
RAG_QUESTION = "Как CDC рекомендует увеличивать высоту ночёвки после 3000 м для акклиматизации?"
CDC_SCOPE = ("https://www.cdc.gov/yellow-book/hcp/environmental-hazards-risks/high-altitude-travel-and-altitude-illness.html",
             "Box 3.5.1 Acclimatization tips")
AUDITED = {"height": 8000, "season": "Spring", "sex": "M", "role": "Climber"}
RARE_SUPPORT = 300   # known-age rows within ±2 years across all peaks
SEASON_RU = {"Spring": "Весна", "Summer": "Лето", "Autumn": "Осень", "Winter": "Зима"}
ROLE_RU = {"Climber": "Восходитель", "Leader": "Руководитель", "Deputy Leader": "Заместитель",
           "Member": "Участник", "Unknown": "Другая роль"}
AGES = np.arange(15, 81)
COLORS = {"with_oxygen": "#135B51", "without_oxygen": "#C2410C"}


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


@st.cache_data(max_entries=64)
def _curve(height, season, sex, role):
    rows = []
    for age in AGES:
        a = int(age)
        rows.append({"age": a,
                     "Сглаженная, с кислородом": smooth_success(height, season, a, sex, True, role),
                     "Сглаженная, без кислорода": smooth_success(height, season, a, sex, False, role),
                     "Лес, с кислородом": predict_success(height, season, a, sex, True, role),
                     "Лес, без кислорода": predict_success(height, season, a, sex, False, role)})
    return pd.DataFrame(rows)


def _support(age):
    support = smooth_report()["support"]
    return support["all_peaks"][age - 15], support["8000m_spring_m"][age - 15]


def _pct(value, rare=False):
    if value is None:
        return "—"
    if rare:
        return f"≈{int(round(value * 20)) * 5}%"
    return f"{round(value * 100):d}%"


def _n(value):
    return f"{value:,}".replace(",", " ")


def _controls():
    with st.container(border=True):
        st.markdown("**Профиль** — меняйте один параметр и смотрите, как меняется оценка и объём данных.")
        left, right = st.columns(2)
        height = left.number_input("Высота вершины, м", min_value=H_MIN, max_value=H_MAX,
                                   value=AUDITED["height"], step=50, key="exp_height")
        season = right.segmented_control("Сезон", SEASONS, default=AUDITED["season"],
                                         format_func=SEASON_RU.get, key="exp_season")
        sex = left.segmented_control("Пол в данных экспедиций", ["M", "F"], default="M",
                                     format_func={"M": "Мужской", "F": "Женский"}.get, key="exp_sex")
        role = right.selectbox("Роль в экспедиции", ROLES, index=ROLES.index("Climber"),
                               format_func=ROLE_RU.get, key="exp_role")
        age = st.slider("Возраст, лет", 15, 80, 60, key="exp_age")
    return int(height), season or AUDITED["season"], sex or "M", role, int(age)


def _curve_chart(frame, age, audited):
    data = frame.copy()
    data["Записей ±2 года"] = smooth_report()["support"]["all_peaks"]
    series = []
    if audited:
        band = smooth_report()["profile_8000m_spring_m_climber"]
        for name, key in (("с кислородом", "with_oxygen"), ("без кислорода", "without_oxygen")):
            data[f"low {key}"] = band[key]["low"]
            data[f"span {key}"] = np.array(band[key]["high"]) - np.array(band[key]["low"])
            series += [
                {"type": "line", "name": f"low {key}", "stack": key, "encode": {"x": "age", "y": f"low {key}"},
                 "lineStyle": {"opacity": 0}, "showSymbol": False, "tooltip": {"show": False},
                 "silent": True, "legendHoverLink": False},
                {"type": "line", "name": f"95% бутстрэп, {name}", "stack": key,
                 "encode": {"x": "age", "y": f"span {key}"}, "lineStyle": {"opacity": 0},
                 "areaStyle": {"opacity": 0.18, "color": COLORS[key]}, "itemStyle": {"color": COLORS[key]},
                 "showSymbol": False, "tooltip": {"show": False}},
            ]
    for name in frame.columns[1:]:
        color = COLORS["with_oxygen" if name.endswith("с кислородом") else "without_oxygen"]
        item = {"type": "line", "name": name, "showSymbol": False, "encode": {"x": "age", "y": name},
                "itemStyle": {"color": color}}
        if name.startswith("Лес"):
            item["lineStyle"] = {"type": "dashed", "width": 1, "color": color}
        else:
            item["lineStyle"] = {"width": 3, "color": color}
        series.append(item)
    series[-4]["markLine"] = {"symbol": "none", "data": [{"xAxis": age, "name": f"{age} лет"}],
                              "label": {"formatter": "{b}"}}
    series.append({"type": "bar", "name": "Записей ±2 года", "yAxisIndex": 1,
                   "encode": {"x": "age", "y": "Записей ±2 года"}, "itemStyle": {"opacity": 0.3, "color": "#8C8C8C"},
                   "barWidth": "60%"})
    legend = [s["name"] for s in series if not s["name"].startswith("low ")]
    st.echarts_chart(
        {
            "legend": {"bottom": 0, "data": legend},
            "grid": {"bottom": 95, "right": 60},
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "dataset": {"source": data},
            "xAxis": {"type": "value", "min": 15, "max": 80, "name": "Возраст"},
            "yAxis": [{"type": "value", "min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
                      {"type": "value", "name": "Записей", "splitLine": {"show": False}}],
            "series": series,
        },
        height=440, key="exp_curve",
        alt="Оценки сглаженной модели и леса по возрасту при фиксированных остальных признаках, "
            "с числом записей каждого возраста в данных",
    )


def _why_60_70(audit):
    smooth = smooth_report()["profile_8000m_spring_m_climber"]
    cohorts = {(c["age"], c["oxygen"]): c for c in (audit or {}).get("comparable_cohorts", [])}
    rows = []
    for age in (60, 70):
        i = age - 15
        for oxygen, key, label in ((True, "with_oxygen", "с кислородом"), (False, "without_oxygen", "без кислорода")):
            c = cohorts.get((age, oxygen))
            rows.append({
                "Возраст": age, "Кислород": label,
                "Лес": _pct(predict_success(8000, "Spring", age, "M", oxygen)),
                "Сглаженная": _pct(smooth[key]["estimate"][i]),
                "95% бутстрэп": f"{_pct(smooth[key]['low'][i])}–{_pct(smooth[key]['high'][i])}",
                "Наблюдалось (±4 года)": f"{_pct(c['observed'])} из {c['rows']}" if c else "—",
            })
    with st.expander("Почему прежний лес давал 21,55% в 60 и 25,47% в 70 лет без кислорода",
                     icon=":material/help:", expanded=True):
        st.table(pd.DataFrame(rows))
        st.markdown(
            "- **Лес почти не использует кислород.** В нём 430 входных столбцов, из них 421 — роли "
            "экспедиции после one-hot. При `max_features='sqrt'` каждое разбиение выбирает примерно из 20 "
            "случайных столбцов, поэтому кислород попадает лишь в 1,4% разбиений, а возраст — в 51%. "
            "Оценка без кислорода смешивает участников с кислородом и без, и выходит около 21–25% "
            "вместо наблюдаемых 4–5%.\n"
            "- **Рост с 60 до 70 лет — шум листьев, а не эффект возраста.** После 65 лет известный "
            "возраст есть лишь у 881 участника, после 70 — у 257. Отдельные деревья делят возраст "
            "по случайным порогам, и среднее леса скачет.\n"
            "- **Что изменено.** Основной стала регуляризованная логистическая модель со сплайнами возраста "
            "и высоты и взаимодействиями кислорода. Монотонность ей не навязывалась. Её выбрали по "
            "калибровке на тех же отложенных экспедициях, а не по форме кривой.\n"
            "- **Пределы.** Это частоты успеха в исторических гималайских экспедициях, а не шанс "
            "конкретного человека. Модель не знает подготовки, погоды, маршрута и шерп. Возраст "
            "здесь не причина: старшие участники отбирались иначе. Бутстрэп по экспедициям отражает "
            "только разброс выборки, но не ошибку самой формы модели.")


def _model_check(audit):
    report = smooth_report()
    primary = report["primary_split"]
    rows = [{"Модель": "Сглаженная логистическая", **{k: primary["smooth_logistic"][k]
                                                       for k in ("roc_auc", "brier", "ece")}},
            {"Модель": "Лес в приложении", **{k: primary["shipped_forest"][k]
                                              for k in ("roc_auc", "brier", "ece")}}]
    st.markdown("**Проверка на отложенных экспедициях** (GroupShuffleSplit по экспедициям, 20%, seed 42)")
    st.dataframe(pd.DataFrame(rows).rename(columns={"roc_auc": "ROC-AUC", "brier": "Brier", "ece": "ECE"}),
                 hide_index=True, column_config={k: st.column_config.NumberColumn(format="%.3f")
                                                 for k in ("ROC-AUC", "Brier", "ECE")})
    stability = pd.DataFrame(report["stability"])
    if not stability.empty:
        better = int((stability.smooth_logistic_brier < stability.refit_forest_brier).sum())
        st.caption(f"Ещё {len(stability)} групповых разбиений с переобученным лесом: сглаженная модель лучше "
                   f"по Brier в {better} из {len(stability)}; ECE {stability.smooth_logistic_ece.min():.3f}–"
                   f"{stability.smooth_logistic_ece.max():.3f} против {stability.refit_forest_ece.min():.3f}–"
                   f"{stability.refit_forest_ece.max():.3f}; ROC-AUC отличается не больше чем на "
                   f"{(stability.smooth_logistic_roc_auc - stability.refit_forest_roc_auc).abs().max():.3f}. "
                   "ROC-AUC 0,808 говорит о ранжировании и не гарантирует точных процентов.")
    if audit:
        ages = audit["ages"]
        st.caption(f"Возраст не указан у {ages['missing_age_share']:.1%} участников; пропуски заполнены "
                   f"медианой обучающей части и отмечены отдельным признаком. Участники одной экспедиции "
                   f"делят условия, поэтому разбиение и бутстрэп идут по экспедициям.")


def _rag_section(profile, with_oxygen, without_oxygen, rare):
    height, age = profile[0], profile[-1]
    if st.button("Спросить: как набирать высоту ночёвки", icon=":material/search:", key="exp_rag_ask"):
        import rag  # deferred: the view renders without LM Studio
        with st.spinner("Ищу подтверждение в документах…", show_time=True):
            st.session_state.exp_rag = (profile, rag.ask_docs(RAG_QUESTION, "health", source_scope=CDC_SCOPE))
    saved = st.session_state.get("exp_rag")
    if not saved or saved[0] != profile:
        return
    result = saved[1]
    with st.chat_message("assistant", avatar=":material/landscape:"):
        st.markdown(f"Для профиля на **{height} м** в **{age} лет** сглаженная модель оценивает достижение вершины "
                    f"в **{_pct(with_oxygen, rare)}** с кислородом и **{_pct(without_oxygen, rare)}** без него. "
                    "Рекомендация по темпу набора высоты ночёвки приведена отдельно.")
        if result["status"] == "ok":
            st.markdown(result["answer"])
            for source in result["sources"]:
                with st.expander(source["title"], icon=":material/menu_book:"):
                    st.caption(source["excerpt"])
                    if urlsplit(source["url"]).scheme in {"http", "https"}:
                        st.link_button("Открыть источник", source["url"])
        elif result["status"] == "no_answer":
            st.info("В документах не найдено подтверждение для ответа.")
        else:
            st.warning("Сервис ответов по документам временно недоступен.")


def render_expeditions():
    """Render the expedition model comparison and audit section."""
    st.subheader("Исторические экспедиции: как часто достигали вершины", anchor=False)
    st.caption("Данные гималайских экспедиций. Это описание прошлого, а не прогноз для вас: "
               "подготовка, погода и маршрут в модели не учтены, применимость к Тянь-Шаню не проверена.")
    profile = _controls()
    height, season, sex, role, age = profile
    audit = _load_audit()
    audited = (height, season, sex, role) == tuple(AUDITED.values())
    frame = _curve(height, season, sex, role)
    row = frame.loc[frame.age == age].iloc[0]
    support_all, support_8000 = _support(age)
    rare = support_all < RARE_SUPPORT or age >= 70
    with_o2, without_o2 = row["Сглаженная, с кислородом"], row["Сглаженная, без кислорода"]
    with st.container(horizontal=True):
        st.metric("С кислородом", _pct(with_o2, rare), border=True,
                  help="Сглаженная логистическая модель, выбранная по калибровке")
        st.metric("Без кислорода", _pct(without_o2, rare), border=True)
        st.metric("Прежний лес, с / без", f"{_pct(row['Лес, с кислородом'])} / {_pct(row['Лес, без кислорода'])}",
                  border=True)
        st.metric(f"Записей {age}±2 года", _n(support_all), border=True,
                  help=f"Участники с известным возрастом на всех вершинах; на 8000+ м весной, мужчины: {_n(support_8000)}")
    if rare:
        st.info(f"Редкий профиль: в данных {_n(support_all)} записей этого возраста (±2 года). "
                "Проценты округлены до 5.", icon=":material/info:")
    band = next((b for b in smooth_report().get("oxygen_support", []) if b["from"] <= height <= b["to"]), None)
    if band and band["rows_oxygen_1"] < 100:
        st.warning(f"На вершинах {band['from']}–{band['to']} м кислород использовали только "
                   f"{band['rows_oxygen_1']} участников (без кислорода — {_n(band['rows_oxygen_0'])}). "
                   "Оценка «с кислородом» здесь опирается на данные с более высоких вершин и ненадёжна.",
                   icon=":material/warning:")
    _curve_chart(frame, age, audited)
    if not audited:
        st.caption("Полосы бутстрэпа и наблюдаемые группы посчитаны только для проверенного профиля: "
                   "8000 м, весна, мужчины, восходители.")
    _why_60_70(audit)
    _model_check(audit)
    _rag_section(profile, with_o2, without_o2, rare)
