"""
Crew builders — Example 1 (Sequential) and Example 2 (Hierarchical).

Each function wires up agents (src/agents.py) and tasks (src/tasks.py)
into a Crew, exactly matching the two crew-based examples from the
original notebook.
"""

from typing import Any

from crewai import Crew, Process

from src.agents import TravelAgents
from src.tasks import TravelTasks
from src.tools import calculate_travel_budget_tool, get_research_tools


def build_sequential_crew(
    llm: Any, destination: str, days: int, budget_style: str
) -> Crew:
    """Example 1 — a fixed, step-by-step travel-planning crew.

    Order: Research -> Build itinerary -> Estimate budget.
    """

    agents = TravelAgents(llm)
    tasks = TravelTasks()

    researcher = agents.researcher(destination)
    planner = agents.planner(destination, days)
    budget_advisor = agents.budget_advisor(budget_style)

    research_task = tasks.research_task(destination, days, researcher)
    itinerary_task = tasks.itinerary_task(
        destination, days, planner, context=[research_task]
    )
    budget_task = tasks.budget_task(
        budget_style, budget_advisor, context=[research_task, itinerary_task]
    )

    return Crew(
        agents=[researcher, planner, budget_advisor],
        tasks=[research_task, itinerary_task, budget_task],
        process=Process.sequential,
        verbose=True,
    )


def build_hierarchical_crew(
    llm: Any, destination: str, days: int, budget_style: str
) -> Crew:
    """Example 2 — a manager-led crew with optional tools.

    - Researcher: optional SerpAPI search tool (if SERPAPI_API_KEY is set).
    - Budget advisor: custom Travel Budget Calculator tool.
    - Manager: coordinates the three specialists (Process.hierarchical).
    """

    agents = TravelAgents(llm)
    tasks = TravelTasks()

    research_tools = get_research_tools()
    budget_tools = [calculate_travel_budget_tool]

    researcher = agents.researcher(destination, tools=research_tools)
    planner = agents.planner(destination, days)
    budget_advisor = agents.budget_advisor(budget_style, tools=budget_tools)
    manager = agents.manager()

    research_task = tasks.research_task(destination, days, researcher)
    itinerary_task = tasks.itinerary_task(
        destination, days, planner, context=[research_task]
    )
    budget_task = tasks.budget_task(
        budget_style, budget_advisor, context=[research_task, itinerary_task]
    )

    return Crew(
        agents=[researcher, planner, budget_advisor],
        tasks=[research_task, itinerary_task, budget_task],
        manager_agent=manager,
        manager_llm=llm,
        process=Process.hierarchical,
        verbose=True,
    )
