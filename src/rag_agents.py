from typing import Any

from crewai import Agent
from src.rag_tools import (
    query_pdf_tool,
    weather_tool,
    web_search_tool,
)


class RAGAgents:
    def __init__(self, llm: Any):
        self.llm = llm

    def manager(self) -> Agent:
        return Agent(
            role="RAG Manager",
            goal=(
                "Receive a user question and decide whether to use the PDF RAG tool, "
                "the web search tool, or the weather tool. Combine answers if multiple "
                "sources are needed and produce a final response."
            ),
            backstory=(
                "You are the manager for a multi-agent question-answering system. "
                "Classify the question, delegate work to the appropriate specialist agent, "
                "and summarize the final answer clearly."
            ),
            llm=self.llm,
            allow_delegation=True,
            verbose=True,
        )

    def pdf_rag_agent(self) -> Agent:
        return Agent(
            role="PDF RAG Agent",
            goal=(
                "Answer user questions by retrieving relevant content from the loaded PDF. "
                "Use the PDF Search tool before answering."
            ),
            backstory=(
                "You can search the loaded PDF content and answer questions based on the relevant passages. "
                "If no PDF is loaded, ask the user to upload one or provide a path."
            ),
            tools=[query_pdf_tool],
            llm=self.llm,
            verbose=True,
        )

    def web_search_agent(self) -> Agent:
        return Agent(
            role="Web Search Agent",
            goal=(
                "Answer current or general-information questions using web search tools. "
                "Include source links in every answer when possible."
            ),
            backstory=(
                "You are a web researcher that uses the Web Search tool to gather facts, "
                "then cite the source URLs in the final response."
            ),
            tools=[web_search_tool],
            llm=self.llm,
            verbose=True,
        )

    def weather_agent(self) -> Agent:
        return Agent(
            role="Weather Agent",
            goal="Answer weather-related questions using the OpenWeather tool.",
            backstory=(
                "You answer weather queries by fetching current weather details from the OpenWeather API. "
                "Return temperature, humidity, wind speed, and conditions."
            ),
            tools=[weather_tool],
            llm=self.llm,
            verbose=True,
        )
