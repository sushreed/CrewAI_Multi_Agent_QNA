# CrewAI Travel Planner — Three Orchestration Styles

## What it contains

Three ways to coordinate the same travel-planning agents:

1. **Sequential Process** — tasks run in a fixed order: Research → Itinerary → Budget.
2. **Hierarchical Process** — a Travel Manager delegates to specialist agents; the
   researcher can optionally use a SerpAPI search tool, and the budget advisor uses a
   custom `Travel Budget Calculator` tool.
3. **Flow + Router** — explicit Python control flow: a draft itinerary is created,
   then a router picks a "budget" or "premium" route based on `budget_style`.

## Folder structure

```
crewai-travel-planner/
├── main.py                # CLI entry point — runs any of the 3 examples
├── requirements.txt
├── .env.example
├── README.md
└── src/
    ├── __init__.py
    ├── llm_config.py       # OpenRouter LLM setup (reads .env)
    ├── tools.py             # SerpAPI search tool + custom budget calculator tool
    ├── agents.py            # TravelAgents — one method per agent, used by all 3 examples
    ├── tasks.py              # TravelTasks — one method per task, used by all 3 examples
    ├── crews.py               # build_sequential_crew() / build_hierarchical_crew()
    └── flows.py                # TravelFlowState + build_travel_flow() (Example 3)
```

`agents.py` and `tasks.py` are the shared building blocks — `crews.py` and `flows.py`
both import from them rather than redefining agents/tasks inline, which is the main
structural change from the notebook (there, each example's `build_*` function defined
its own agents and tasks locally).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

## Streamlit App

A Streamlit interface is included for interactive use with the travel planner and the new RAG mode.

```bash
pip install streamlit
streamlit run streamlit_app.py
```

Use the sidebar to select modes, provide destination details, upload a PDF for RAG, and run the system.

## RAG tool details

The RAG mode now exposes these actual tools:

- **Load PDF Document** — load a PDF file into the local index so the RAG system can answer questions from document content.
- **PDF Search** — store normalized document embeddings in a FAISS vector index and retrieve the most relevant passages using cosine similarity.
- **OpenWeather** — fetch current weather details for a city using the OpenWeather API.
- **Web Search** — perform a SerpAPI-backed web search and return top result snippets plus links.

## Notes on the notebook → script conversion

- The notebook used `getpass()` to prompt for the OpenRouter (and optional SerpAPI)
  key interactively in a cell. `src/llm_config.py` and `src/tools.py` read them from
  environment variables (`.env`) instead, since a script isn't run cell-by-cell.
- The notebook ran everything with top-level `await` (fine in Colab/Jupyter, which
  already runs an event loop). `main.py` wraps the async entry point in `asyncio.run()`.
- The "Final Comparison" table and "Assignment 1: AI Career Advisor" markdown/comment
  cells from the notebook were instructional content, not runnable code — they aren't
  part of this script version. The comparison is reproduced below for reference.

| Option | Who controls the steps? | Best use | Travel example |
|---|---|---|---|
| Sequential Crew | Task-list order | Simple fixed pipelines | Research → itinerary → budget |
| Hierarchical Crew | Manager agent | Delegation and collaboration | Travel manager coordinates specialists |
| Flow + Router | Developer's Python logic | Exact paths, conditions, loops | Moderate route vs premium route |
