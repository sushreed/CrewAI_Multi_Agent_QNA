from typing import Any

from crewai import Crew, Process, Task
from src.rag_agents import RAGAgents


def build_rag_crew(llm: Any, question: str) -> Crew:
    agents = RAGAgents(llm)
    manager = agents.manager()
    pdf_agent = agents.pdf_rag_agent()
    web_agent = agents.web_search_agent()
    weather_agent = agents.weather_agent()

    manager_task = Task(
        description=(
            "Answer the following user question using the most appropriate source(s): "
            f"\n\nQuestion: {question}"
        ),
        expected_output=(
            "A clear, concise final answer that may combine PDF retrieval, web search, or weather information."
        ),
        agent=manager,
    )

    return Crew(
        agents=[pdf_agent, web_agent, weather_agent],
        tasks=[manager_task],
        manager_agent=manager,
        manager_llm=llm,
        process=Process.hierarchical,
        verbose=True,
    )
