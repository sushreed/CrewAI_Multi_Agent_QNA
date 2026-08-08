"""
Tools used by the Hierarchical Crew example.

- `get_research_tools()` returns the SerpAPI search tool if a key is
  configured, otherwise an empty list (researcher falls back to the LLM only).
- `calculate_travel_budget` is a custom CrewAI tool the Budget Advisor
  agent uses to verify its cost math.
"""

import os

from crewai.tools import tool


def get_research_tools() -> list:
    """Return [SerpApiGoogleSearchTool()] if SERPAPI_API_KEY is set, else []."""

    serpapi_key = os.getenv("SERPAPI_API_KEY", "").strip()
    if not serpapi_key:
        return []
    # Try to provide the CrewAI-provided SerpAPI tool when available. If the
    # installed `crewai_tools` package does not expose the expected class,
    # fall back to an empty tool list so the researcher agent still works
    # without external search.
    try:
        from crewai_tools import SerpApiGoogleSearchTool

        return [SerpApiGoogleSearchTool()]
    except (ImportError, AttributeError) as exc:
        print(
            "Warning: SerpApiGoogleSearchTool not available in crewai_tools;"
            " continuing without external web search.",
            exc,
        )
        return []


def calculate_travel_budget(
    accommodation_per_day: float,
    food_per_day: float,
    transport_per_day: float,
    activity_cost: float,
    days: int,
) -> str:
    """
    Calculate the estimated total travel cost.

    Use this tool when accommodation, food, transport,
    activity cost, and number of days are available.

    Args:
        accommodation_per_day: Estimated accommodation cost for one day.
        food_per_day: Estimated food cost for one day.
        transport_per_day: Estimated local transport cost for one day.
        activity_cost: Total activity cost for the complete trip.
        days: Total number of travel days.

    Returns:
        A formatted category-wise travel budget.
    """

    accommodation_total = accommodation_per_day * days
    food_total = food_per_day * days
    transport_total = transport_per_day * days

    total_cost = accommodation_total + food_total + transport_total + activity_cost

    return f"""
Travel Budget Calculation

Accommodation:
{accommodation_per_day:.2f} x {days} days
= {accommodation_total:.2f}

Food:
{food_per_day:.2f} x {days} days
= {food_total:.2f}

Local transport:
{transport_per_day:.2f} x {days} days
= {transport_total:.2f}

Activities:
{activity_cost:.2f}

Total estimated cost:
{total_cost:.2f}
""".strip()


calculate_travel_budget_tool = tool("Travel Budget Calculator")(
    calculate_travel_budget
)
