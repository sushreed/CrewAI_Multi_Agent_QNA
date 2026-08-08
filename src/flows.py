"""
Flow builder — Example 3 (Flow + Router).

Unlike the Crew-based examples, the path here is controlled explicitly by
Python logic: `@start()` creates a draft, `@router()` picks a route based
on budget_style, and `@listen("route_name")` runs only for that route.
"""

from importlib import import_module
from typing import Any

from crewai import Crew, Process
from pydantic import BaseModel

from src.agents import TravelAgents
from src.tasks import TravelTasks


def _extract_raw(result):
    return getattr(result, "raw", result)


class TravelFlowState(BaseModel):
    """Data shared between Flow steps."""

    destination: str = "Bali"
    days: int = 3
    budget_style: str = "moderate"
    draft_plan: str = ""
    final_plan: str = ""


def build_travel_flow(llm: Any) -> Any:
    """Return a TravelPlanningFlow class bound to the given LLM.

    A class (not an instance) is returned because CrewAI Flow steps are
    defined as methods discovered via decorators at class-definition
    time; the LLM is captured via closure so every step can build agents
    with it.
    """

    try:
        flow_module = import_module("crewai.flow.flow")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "CrewAI flow support is not installed in this environment. "
            "Please install a CrewAI version that includes flow or remove flow mode."
        ) from exc

    Flow = flow_module.Flow
    start = flow_module.start
    router = flow_module.router
    listen = flow_module.listen

    agents = TravelAgents(llm)
    tasks = TravelTasks()

    class TravelPlanningFlow(Flow[TravelFlowState]):
        """A small Flow demonstrating explicit steps and conditional routing."""

        @start()
        async def create_draft(self):
            """STEP 1: A simple agent creates the initial itinerary."""

            planner = agents.simple_planner(self.state.destination)
            task = tasks.draft_itinerary_task(
                self.state.destination, self.state.days, planner
            )

            crew = Crew(
                agents=[planner],
                tasks=[task],
                process=Process.sequential,
                verbose=True,
            )

            result = crew.kickoff()
            self.state.draft_plan = _extract_raw(result)

            print("STEP 1 COMPLETE: Draft itinerary created.")
            return self.state.draft_plan

        @router(create_draft)
        def choose_budget_route(self):
            """STEP 2: Python chooses the next path."""

            style = self.state.budget_style.lower().strip()

            if style in {"luxury", "premium"}:
                print("ROUTER DECISION: premium_route")
                return "premium_route"

            print("ROUTER DECISION: budget_route")
            return "budget_route"

        @listen("budget_route")
        async def optimize_for_budget(self):
            """ROUTE A: Runs for budget or moderate travel styles."""

            advisor = agents.savings_advisor()
            task = tasks.optimize_for_budget_task(
                self.state.budget_style, self.state.draft_plan, advisor
            )

            crew = Crew(agents=[advisor], tasks=[task], process=Process.sequential)
            result = crew.kickoff()
            self.state.final_plan = _extract_raw(result)
            return self.state.final_plan

        @listen("premium_route")
        async def enhance_for_premium(self):
            """ROUTE B: Runs only for luxury or premium travel styles."""

            concierge = agents.luxury_concierge()
            task = tasks.enhance_for_premium_task(self.state.draft_plan, concierge)

            crew = Crew(agents=[concierge], tasks=[task], process=Process.sequential)
            result = crew.kickoff()
            self.state.final_plan = _extract_raw(result)
            return self.state.final_plan

    return TravelPlanningFlow
