"""
Agent definitions for the Travel Planner project.

Every agent used across the three orchestration styles (Sequential,
Hierarchical, Flow+Router) lives here as a method on `TravelAgents`, so
agent construction is defined once and reused by src/crews.py and
src/flows.py.
"""

from typing import Any

from crewai import Agent


class TravelAgents:
    """Factory for every Agent used in this project."""

    def __init__(self, llm: Any):
        self.llm = llm

    # ---------------------------------------------------------------
    # Shared by Sequential + Hierarchical examples
    # ---------------------------------------------------------------
    def researcher(self, destination: str, tools: list | None = None) -> Agent:
        """Destination Researcher — gathers attractions, food, transport, tips."""
        return Agent(
            role="Destination Researcher",
            goal=f"Find useful and accurate travel information about {destination}",
            backstory=(
                "You are a travel researcher who investigates attractions, "
                "food, culture, transport, and practical travel information. "
                "Use web search when it is available."
            ),
            tools=tools or [],
            llm=self.llm,
            verbose=True,
        )

    def planner(self, destination: str, days: int) -> Agent:
        """Itinerary Planner — turns research into a day-wise schedule."""
        return Agent(
            role="Itinerary Planner",
            goal=f"Design a practical {days}-day plan for {destination}",
            backstory=(
                "You convert destination research into a balanced daily "
                "itinerary. You group nearby attractions together and avoid "
                "unrealistic travel schedules."
            ),
            llm=self.llm,
            verbose=True,
        )

    def budget_advisor(self, budget_style: str, tools: list | None = None) -> Agent:
        """Budget Advisor — estimates and verifies trip costs."""
        return Agent(
            role="Budget Advisor",
            goal=f"Keep the travel plan appropriate for a {budget_style} traveler",
            backstory=(
                "You estimate accommodation, food, transport, and activity "
                "expenses. You use the budget calculator to verify the "
                "mathematical total."
            ),
            tools=tools or [],
            llm=self.llm,
            verbose=True,
        )

    # ---------------------------------------------------------------
    # Hierarchical example only
    # ---------------------------------------------------------------
    def manager(self) -> Agent:
        """Travel Manager — coordinates the specialist agents."""
        return Agent(
            role="Travel Manager",
            goal="Coordinate the specialists and produce one consistent travel plan",
            backstory=(
                "You delegate work, review specialist outputs, identify "
                "missing information, and resolve gaps."
            ),
            llm=self.llm,
            allow_delegation=True,
            verbose=True,
        )

    # ---------------------------------------------------------------
    # Flow + Router example only
    # ---------------------------------------------------------------
    def simple_planner(self, destination: str) -> Agent:
        """Travel Planner — creates the initial draft itinerary in the Flow."""
        return Agent(
            role="Travel Planner",
            goal=f"Create a simple trip plan for {destination}",
            backstory="You create short and practical itineraries.",
            llm=self.llm,
            verbose=True,
        )

    def savings_advisor(self) -> Agent:
        """Savings Advisor — budget/moderate route in the Flow."""
        return Agent(
            role="Savings Advisor",
            goal="Reduce travel cost without removing the main experiences",
            backstory="You find practical ways to save money while traveling.",
            llm=self.llm,
            verbose=True,
        )

    def luxury_concierge(self) -> Agent:
        """Luxury Travel Concierge — premium route in the Flow."""
        return Agent(
            role="Luxury Travel Concierge",
            goal="Upgrade a trip with comfortable and premium experiences",
            backstory=(
                "You recommend high-quality stays, dining, and private transport."
            ),
            llm=self.llm,
            verbose=True,
        )
