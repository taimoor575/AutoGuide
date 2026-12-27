import html
import math
import re

import pymupdf
import streamlit as st

import config
from src.generator import LLMError, get_llm, is_refusal
from src.pipeline import answer
from src.retrievers import RETRIEVERS, get_embedder, load_car

STATIC = config.BASE_DIR / "static"

CAR_INFO = {
    "cultus": {"body": "Hatchback", "manual": "Suzuki Celerio manual, March 2026 (India)",
               "accent": "#e53935", "orbit": "55deg 78deg 72%", "target": "auto auto auto",
               "credit": '"2024 Suzuki Celerio GL" by Ddiaz Design (CC BY-NC-SA 4.0)'},
    "civic": {"body": "Sedan", "manual": "2022 Civic Sedan manual, US edition",
              "accent": "#2f7df6", "orbit": "35deg 78deg 72%", "target": "auto auto auto",
              "credit": '"Honda Civic Sedan Touring US 2022" by Nieve5677 (CC BY 4.0)'},
    "corolla": {"body": "Sedan", "manual": "2016 Corolla manual, US/Canada edition",
                "accent": "#d9dee5", "orbit": "0deg 78deg 70%", "target": "0m 0.69m 0m",
                "credit": '"toyota-corolla-e170-2017" by Blender Boy (CC BY-SA 4.0)'},
}

QUICK_QUESTIONS = [
    ("Check engine light", ":material/car_repair:", "amber",
     "What does the check engine (malfunction indicator) light mean and what should I do?"),
    ("Tyre pressure", ":material/tire_repair:", "amber",
     "What is the recommended tyre pressure and where can I find it?"),
    ("Oil warning light", ":material/oil_barrel:", "red",
     "What does the engine oil pressure warning light mean and what should I do?"),
    ("Battery warning light", ":material/battery_alert:", "red",
     "What does the battery (charging system) warning light mean and what should I do?"),
    ("Temperature warning light", ":material/device_thermostat:", "red",
     "What does the engine coolant temperature warning light mean and what should I do?"),
]

GAUGE_FULL_SCALE = {"BM25": 40, "Dense": 1.0, "Hybrid": 2 / (config.RRF_K + 1)}

st.set_page_config(page_title="AutoGuide PK", page_icon=":material/directions_car:",
                   layout="wide", initial_sidebar_state="collapsed")


@st.cache_resource(show_spinner="Loading the manual indexes and the embedding model...")
def load_everything():
    for car in config.CARS:
        load_car(car)
    get_embedder()
    return True


def select_car(car):
    st.session_state.car = car


def gauge_svg(score, full_scale, colour):
    fraction = max(0.0, min(score / full_scale, 1.0))
    angle = math.radians(180 - 180 * fraction)
    tip_x, tip_y = 100 + 62 * math.cos(angle), 100 - 62 * math.sin(angle)
    arc_x, arc_y = 100 + 80 * math.cos(angle), 100 - 80 * math.sin(angle)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 132" font-family="sans-serif">
      <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="#2e353f" stroke-width="12" stroke-linecap="round"/>
      <path d="M20 100 A80 80 0 0 1 {arc_x:.1f} {arc_y:.1f}" fill="none" stroke="{colour}" stroke-width="12" stroke-linecap="round"/>
      <line x1="100" y1="100" x2="{tip_x:.1f}" y2="{tip_y:.1f}" stroke="#e8eaed" stroke-width="3" stroke-linecap="round"/>
      <circle cx="100" cy="100" r="6" fill="#e8eaed"/>
      <text x="20" y="122" text-anchor="middle" fill="#8b95a1" font-size="11">0</text>
      <text x="180" y="122" text-anchor="middle" fill="#8b95a1" font-size="11">{full_scale:.3g}</text>
      <text x="100" y="128" text-anchor="middle" fill="#e8eaed" font-size="17" font-weight="bold">{score:.3f}</text>
    </svg>"""


@st.cache_data(show_spinner=False)
def page_count(car):
    with pymupdf.open(config.MANUALS_DIR / f"{car}.pdf") as manual:
        return len(manual)


@st.cache_data(show_spinner=False, max_entries=40)
def render_page(car, page):
    with pymupdf.open(config.MANUALS_DIR / f"{car}.pdf") as manual:
        return manual[page - 1].get_pixmap(dpi=130).tobytes("png")


def turn_page(step, last_page):
    st.session_state.manual_page = min(max(st.session_state.manual_page + step, 1), last_page)


@st.dialog("Owner's manual", width="large")
def show_manual(car, cited_page):
    last_page = page_count(car)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.button("Previous", icon=":material/chevron_left:", on_click=turn_page, args=(-1, last_page),
                  disabled=st.session_state.manual_page <= 1)
        page = st.number_input(f"Page (1 to {last_page})", min_value=1, max_value=last_page,
                               step=1, key="manual_page", width=170)
        st.button("Next", icon=":material/chevron_right:", icon_position="right", on_click=turn_page,
                  args=(1, last_page), disabled=st.session_state.manual_page >= last_page)

    note = f"{config.CARS[car]} manual · page {page} of {last_page}"
    if page == cited_page:
        note += " · this page was cited in the answer"
    elif not 1 <= cited_page <= last_page:
        note += f" · the answer cited page {cited_page}, which this manual does not have"
    st.caption(note)
    st.image(render_page(car, page), alt=f"Page {page} of the {config.CARS[car]} owner's manual")


def short_reason(error_text):
    if "GROQ_API_KEY is missing" in error_text:
        return "no API key"
    if "rejected" in error_text:
        return "invalid API key"
    if "RateLimit" in error_text:
        return "rate limit reached"
    if "Connection" in error_text or "Timeout" in error_text:
        return "no internet connection"
    return "language model error"


def page_button(label, page, key):
    if st.button(label, key=key, help="Open the manual at this page"):
        st.session_state.manual_page = min(max(page, 1), page_count(car))
        show_manual(car, page)


def show_message(message, key):
    if message["role"] == "user":
        with st.chat_message("user"):
            st.markdown(message["text"])
    elif message["role"] == "fallback":
        with st.chat_message("assistant", avatar=":material/menu_book:"):
            with st.container(key=f"fallback_{key}"):
                st.html(f'<div class="ag-warning">Answer generation unavailable '
                        f'({html.escape(message["reason"])}) - showing the most relevant manual pages.</div>')
                for number, passage in enumerate(message["passages"]):
                    page_button(f"{car_name} · Page {passage['page']}", passage["page"], f"pagechip_{key}_{number}")
                    st.text(passage["text"])
    else:
        if is_refusal(message["text"]):
            kind, label = "notfound", "Not in the manual"
        elif message["use_rag"]:
            kind, label = "answer", f"From the {car_name} owner's manual"
        else:
            kind, label = "norag", "Language model only (RAG is off)"
        text = re.sub(r"\s*Pages?:[\d,\s]*$", "", message["text"]).strip()

        with st.chat_message("assistant", avatar=":material/directions_car:"):
            with st.container(key=f"{kind}_{key}"):
                st.html(f'<div class="ag-label">{label}</div>')
                st.markdown(text)
                if message["pages"] and kind == "answer":
                    with st.container(horizontal=True, gap="small"):
                        for number, page in enumerate(message["pages"]):
                            page_button(f"Page {page}", page, f"pagechip_{key}_{number}")


if "car" not in st.session_state:
    st.session_state.car = "cultus"
    st.session_state.history = {car: [] for car in config.CARS}

car = st.session_state.car
car_name = config.CARS[car]
history = st.session_state.history[car]

st.html(STATIC / "style.css")
st.html(f"<style>:root {{ --accent: {CAR_INFO[car]['accent']}; }}</style>")

with st.sidebar:
    st.header("Engineer mode")
    st.caption("How the answer is produced. These settings apply to the next question.")
    retriever_label = st.radio("Retriever", ["BM25", "Dense", "Hybrid"], index=1,
                               help="BM25 matches keywords, Dense matches meaning, Hybrid combines "
                                    "both with Reciprocal Rank Fusion. Dense scored best in our evaluation.")
    use_rag = st.toggle("Use RAG", value=True,
                        help="Off = the language model answers alone, without the manual.")

st.html("""
<div class="ag-header">
  <div class="ag-wheel"></div>
  <div>
    <div class="ag-title">AutoGuide PK</div>
    <div class="ag-tagline">Ask your car's owner's manual</div>
  </div>
</div>""")

llm_problem = None
try:
    get_llm()
except LLMError as error:
    llm_problem = str(error)

load_everything()

for column, (key, name) in zip(st.columns(3), config.CARS.items()):
    info = CAR_INFO[key]
    card_key = "card_selected" if key == car else f"card_{key}"
    with column, st.container(border=True, key=card_key):
        st.html(f"""
        <div class="ag-card-name">{name}</div>
        <div class="ag-card-body">{info['body']}</div>
        <div class="ag-card-manual">{info['manual']}</div>""")
        st.button(f"Select {name}", key=f"pick_{key}", on_click=select_car, args=(key,))

showroom, chat = st.columns([11, 9], gap="medium")

with showroom, st.container(key="showroom"):
    if st.session_state.get("show_3d", True):
        viewer = (STATIC / "viewer.html").read_text(encoding="utf-8")
        viewer = (viewer.replace("__CAR__", car).replace("__NAME__", car_name)
                        .replace("__ORBIT__", CAR_INFO[car]["orbit"])
                        .replace("__TARGET__", CAR_INFO[car]["target"]))
        st.iframe(viewer, height=385, alt=f"3D model of the {car_name}")
    else:
        st.image(STATIC / "img" / f"{car}.png", alt=f"Picture of the {car_name}")
    with st.container(horizontal=True, vertical_alignment="center"):
        st.toggle("3D view", value=True, key="show_3d",
                  help="Turn this off if the laptop is slow. A still picture is shown instead.")
        note = "Representative model: " if car == "cultus" else "3D model: "
        st.caption(note + CAR_INFO[car]["credit"] + ", simplified and repainted.")

with chat, st.container(border=True, key="chat_panel"):
    log = st.container(height=275, border=False)

    question = None
    with st.container(horizontal=True, gap="small"):
        for label, icon, colour, chip_question in QUICK_QUESTIONS:
            if st.button(label, icon=icon, key=f"chip_{colour}_{label}"):
                question = chip_question

    typed = st.chat_input(f"Ask about the {car_name}...")
    question = typed or question

    with log:
        if not history and not question:
            st.caption(f"Ask a question about the {car_name}, or tap a warning light below.")
            if llm_problem:
                st.caption(f"Answer generation is unavailable ({short_reason(llm_problem)}). "
                           "Questions will show the most relevant manual pages instead.")
        for index, message in enumerate(history):
            show_message(message, f"{car}_{index}")

        if question:
            user_message = {"role": "user", "text": question}
            history.append(user_message)
            show_message(user_message, f"{car}_{len(history) - 1}")

            loading = st.empty()
            loading.html('<div class="ag-loading"><div class="ag-wheel ag-spin"></div>Checking the manual…</div>')
            try:
                result = answer(question, car, retriever=retriever_label.lower(), use_rag=use_rag)
                reply = {"role": "assistant", "text": result["answer"], "pages": result["pages"],
                         "passages": result["passages"], "use_rag": use_rag, "retriever": retriever_label}
            except LLMError as error:
                passages = RETRIEVERS[retriever_label.lower()](question, car, config.TOP_K)
                reply = {"role": "fallback", "reason": short_reason(str(error)), "passages": passages,
                         "use_rag": use_rag, "retriever": retriever_label}
            loading.empty()

            history.append(reply)
            show_message(reply, f"{car}_{len(history) - 1}")

answers = [message for message in history if message["role"] != "user" and message["passages"]]
with st.sidebar:
    st.divider()
    st.subheader("Last answer")
    if not answers:
        st.caption("Ask a question to see what the retriever found.")
    else:
        last = answers[-1]
        top_score = last["passages"][0]["score"]
        st.markdown("**Retrieval confidence**")
        st.image(gauge_svg(top_score, GAUGE_FULL_SCALE[last["retriever"]], CAR_INFO[car]["accent"]),
                 width=230, alt=f"Gauge showing a top passage score of {top_score:.3f}")
        st.caption(f"{last['retriever']} score of the top passage. A raw score, not a probability.")
        if last["role"] == "fallback":
            st.caption("Answer generation was unavailable: these passages were shown instead of an answer.")
        elif not last["use_rag"]:
            st.caption("RAG was off: these passages were found but not given to the language model.")

        with st.expander("Top 5 retrieved passages"):
            for passage in last["passages"]:
                st.markdown(f"**Rank {passage['rank']}** · Page {passage['page']} · score {passage['score']:.3f}")
                st.text(passage["text"])
