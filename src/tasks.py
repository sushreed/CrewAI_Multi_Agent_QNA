"""
Task definitions for the Travel Planner project.

Every task used across the three orchestration styles lives here as a
method on `TravelTasks`, mirroring src/agents.py.
"""

from crewai import Agent, Task


class TravelTasks:
    """Factory for every Task used in this project."""

    # ---------------------------------------------------------------
    # Shared by Sequential + Hierarchical examples
    # ---------------------------------------------------------------
    def research_task(self, destination: str, days: int, agent: Agent) -> Task:
        return Task(
            description=(
                f"Research attractions, food, transport, culture, and important "
                f"travel tips for {destination} for a {days}-day visit. "
                "Use the web-search tool when it is available and useful."
            ),
            expected_output=(
                "A concise destination briefing containing attractions, food "
                "recommendations, transport advice, and travel tips."
            ),
            agent=agent,
        )

    def itinerary_task(
        self, destination: str, days: int, agent: Agent, context: list[Task]
    ) -> Task:
        return Task(
            description=(
                f"Using the destination research, prepare a realistic {days}-day "
                f"itinerary for {destination}. Divide each day into Morning, "
                "Afternoon, and Evening. Group nearby activities together."
            ),
            expected_output=(
                "A practical day-wise itinerary with Morning, Afternoon, and "
                "Evening activities."
            ),
            agent=agent,
            context=context,
        )

    def budget_task(
        self, budget_style: str, agent: Agent, context: list[Task]
    ) -> Task:
        return Task(
            description=(
                f"Review the research and itinerary and estimate the cost of the "
                f"trip for a {budget_style} traveler.\n\n"
                "Provide reasonable estimated values for:\n"
                "- Accommodation per day\n"
                "- Food per day\n"
                "- Local transport per day\n"
                "- Total activity cost\n\n"
                "Use the Travel Budget Calculator tool to calculate and verify "
                "the final total. State the currency and provide three "
                "money-saving suggestions."
            ),
            expected_output=(
                "A category-wise cost breakdown, verified total trip cost, "
                "currency, and money-saving recommendations."
            ),
            agent=agent,
            context=context,
        )

    # ---------------------------------------------------------------
    # Flow + Router example only
    # ---------------------------------------------------------------
    def draft_itinerary_task(self, destination: str, days: int, agent: Agent) -> Task:
        return Task(
            description=(
                f"Create a {days}-day draft itinerary for {destination}. "
                "Keep it concise."
            ),
            expected_output="A short day-wise draft itinerary.",
            agent=agent,
        )

    def optimize_for_budget_task(
        self, budget_style: str, draft_plan: str, agent: Agent
    ) -> Task:
        return Task(
            description=(
                f"Improve this itinerary for a {budget_style} traveler. Add "
                "approximate category costs and three saving tips.\n\n"
                f"DRAFT ITINERARY:\n{draft_plan}"
            ),
            expected_output="A budget-conscious final itinerary with cost guidance.",
            agent=agent,
        )

    def enhance_for_premium_task(self, draft_plan: str, agent: Agent) -> Task:
        return Task(
            description=(
                "Upgrade the following draft with premium accommodation, dining, "
                "transport, and one special experience.\n\n"
                f"DRAFT ITINERARY:\n{draft_plan}"
            ),
            expected_output="A premium final itinerary with upgraded experiences.",
            agent=agent,
        )
