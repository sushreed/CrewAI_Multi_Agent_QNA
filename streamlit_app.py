import os
import tempfile

import streamlit as st
from src.crews import build_hierarchical_crew, build_sequential_crew
from src.flows import build_travel_flow
from src.llm_config import get_llm
from src.rag_tools import load_pdf_document
from src.rag_workflow import build_rag_crew


def _extract_raw(result):
    return getattr(result, "raw", result)


def run_sequential(llm, destination, days, budget_style):
    crew = build_sequential_crew(llm, destination, days, budget_style)
    result = crew.kickoff()
    return _extract_raw(result)


def run_hierarchical(llm, destination, days, budget_style):
    crew = build_hierarchical_crew(llm, destination, days, budget_style)
    result = crew.kickoff()
    return _extract_raw(result)


def run_flow(llm, destination, days, budget_style):
    TravelPlanningFlow = build_travel_flow(llm)
    flow = TravelPlanningFlow()
    result = flow.kickoff(
        inputs={
            "destination": destination,
            "days": days,
            "budget_style": budget_style,
        }
    )
    return _extract_raw(result)


def run_rag(llm, question, pdf_path):
    if not question:
        raise ValueError("Please enter a travel question.")

    if pdf_path:
        load_pdf_document(pdf_path)

    crew = build_rag_crew(llm, question)
    result = crew.kickoff()
    return _extract_raw(result)


st.set_page_config(
    page_title="CrewAI Travel Planner",
    page_icon="✈️",
    layout="wide",
)

st.title("AI Travel Planner")
st.markdown(
    "Create a personalized travel plan or ask questions using an optional travel "
    "document, current weather, and web search."
)

PLANNER_OPTIONS = {
    "Quick Trip Plan": "sequential",
    "Expert-Planned Trip": "hierarchical",
    "Personalized Trip Plan": "flow",
    "Ask a Travel Question": "rag",
}

with st.sidebar:
    st.header("Settings")
    selected_option = st.selectbox(
        "What would you like to do?",
        list(PLANNER_OPTIONS),
    )
    mode = PLANNER_OPTIONS[selected_option]
    destination = st.text_input("Destination", "Bali")
    days = st.number_input("Days", min_value=1, max_value=30, value=3)
    budget_style = st.selectbox(
        "Budget Style",
        ["budget", "moderate", "luxury"],
        index=1,
    )
    question = st.text_input("Travel Question", "What is the best travel plan?" if mode == "rag" else "")
    pdf_file = st.file_uploader("Upload a travel document (optional)", type=["pdf"])
    language_model_access = st.text_input(
        "Language model access", type="password"
    )
    weather_service_access = st.text_input(
        "Weather service access (optional)", type="password"
    )
    web_search_access = st.text_input(
        "Web search access (optional)", type="password"
    )
    

if pdf_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_file.read())
        pdf_path = tmp.name
else:
    pdf_path = ""

if st.button("Run"):
    try:
        os.environ["OPENROUTER_API_KEY"] = language_model_access
        os.environ["OPENWEATHER_API_KEY"] = weather_service_access
        os.environ["SERPAPI_API_KEY"] = web_search_access
        llm = get_llm()

        with st.spinner(f"Preparing your {selected_option.lower()}..."):
            if mode == "sequential":
                output = run_sequential(llm, destination, days, budget_style)
            elif mode == "hierarchical":
                output = run_hierarchical(llm, destination, days, budget_style)
            elif mode == "flow":
                output = run_flow(llm, destination, days, budget_style)
            else:
                output = run_rag(llm, question, pdf_path)

        st.success("Run completed")
        st.code(output, language="text")
    except Exception as exc:
        st.error(f"Execution failed: {exc}")

with st.expander("Tool details"):
    st.markdown(
        "- **Travel document** — find relevant information in an uploaded PDF.\n"
        "- **Current weather** — check conditions for a city and country.\n"
        "- **Web search** — find up-to-date travel information and useful links."
    )

with st.expander("How to use"):
    st.markdown(
        "1. Choose what you would like to do from the sidebar.\n"
        "2. Provide your destination, trip length, and preferred budget.\n"
        "3. To ask a travel question, enter your question and optionally upload a PDF.\n"
        "4. Click Run and review the agent output."
    )
