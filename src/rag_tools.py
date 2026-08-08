import os
from typing import Any, List

import faiss
import numpy as np
import requests
from crewai.tools import tool
from openai import OpenAI
from pypdf import PdfReader

PDF_CHUNK_SIZE = int(os.getenv("PDF_CHUNK_SIZE", "900"))
PDF_CHUNK_OVERLAP = int(os.getenv("PDF_CHUNK_OVERLAP", "200"))


class PDFIndex:
    def __init__(self) -> None:
        self.chunks: List[str] = []
        self.index: Any = None
        self.dimension: int = 0
        self.path: str = ""

    def _chunk_text(self, text: str) -> List[str]:
        text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        if not text:
            return []

        chunks: List[str] = []
        pointer = 0
        length = len(text)

        while pointer < length:
            end = min(pointer + PDF_CHUNK_SIZE, length)
            chunk = text[pointer:end]
            chunks.append(chunk)
            pointer += PDF_CHUNK_SIZE - PDF_CHUNK_OVERLAP

        return chunks

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "An OpenRouter or OpenAI API key is required to search PDF content."
            )

        client = OpenAI(
            api_key=api_key,
            base_url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"),
        )
        default_model = (
            "openai/text-embedding-3-small"
            if os.getenv("OPENROUTER_API_KEY")
            else "text-embedding-3-small"
        )
        embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", default_model)
        response = client.embeddings.create(model=embedding_model, input=texts)
        return [item.embedding for item in response.data]

    def load_pdf(self, path: str) -> str:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"PDF file not found: {path}")

        self.path = path
        self.chunks.clear()
        self.index = None
        self.dimension = 0

        reader = PdfReader(path)
        for page in reader.pages:
            text = page.extract_text() or ""
            self.chunks.extend(self._chunk_text(text))

        if not self.chunks:
            raise RuntimeError(f"No text could be extracted from {path}.")

        embeddings = self._embed_texts(self.chunks)
        if not embeddings:
            raise RuntimeError("Embedding generation failed for the PDF chunks.")

        vectors = np.asarray(embeddings, dtype="float32")
        if vectors.ndim != 2 or vectors.shape[1] == 0:
            raise RuntimeError("The embedding service returned invalid vectors.")

        self.dimension = int(vectors.shape[1])
        faiss.normalize_L2(vectors)
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(vectors)
        return f"Loaded {len(self.chunks)} PDF chunks from {os.path.basename(path)}."

    def search(self, query: str, top_k: int = 3) -> List[str]:
        if self.index is None or not self.chunks:
            return []

        query_vector = np.asarray(self._embed_texts([query]), dtype="float32")
        if query_vector.ndim != 2 or query_vector.shape[1] != self.dimension:
            raise RuntimeError("The query embedding has an unexpected dimension.")

        faiss.normalize_L2(query_vector)
        result_count = min(max(int(top_k), 1), len(self.chunks))
        similarities, indices = self.index.search(query_vector, result_count)

        results = []
        for similarity, idx in zip(similarities[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append(f"[{similarity:.3f}] {self.chunks[idx]}")

        return results


pdf_index = PDFIndex()


def load_pdf_document(pdf_path: str) -> str:
    """Load a PDF into the RAG index so the PDF RAG Agent can answer questions."""
    return pdf_index.load_pdf(pdf_path)


def query_pdf(query: str, top_k: int = 3) -> str:
    """Search the loaded PDF and return the most relevant text chunks."""
    if pdf_index.index is None:
        return "No PDF is loaded. Provide a valid PDF path when running the RAG system."

    matches = pdf_index.search(query, top_k=top_k)
    if not matches:
        return "PDF search returned no relevant passages."

    return "\n\n---\n\n".join(matches)


def get_weather(city: str, country_code: str = "", units: str = "metric") -> str:
    """Return current weather details from the OpenWeather API."""
    api_key = os.getenv("OPENWEATHER_API_KEY", "").strip()
    if not api_key:
        return "Current weather access was not provided."

    location = city.strip()
    if country_code.strip():
        location = f"{location},{country_code.strip()}"

    url = "https://api.openweathermap.org/data/2.5/weather"
    response = requests.get(
        url,
        params={"q": location, "appid": api_key, "units": units},
        timeout=20,
    )
    if response.status_code != 200:
        return f"OpenWeather request failed: {response.status_code} - {response.text}"

    data = response.json()
    weather = data.get("weather", [{}])[0]
    main = data.get("main", {})
    wind = data.get("wind", {})

    return (
        f"Weather for {data.get('name', city)}:\n"
        f"Condition: {weather.get('description', 'unknown').title()}\n"
        f"Temperature: {main.get('temp', 'N/A')} {units}\n"
        f"Feels like: {main.get('feels_like', 'N/A')} {units}\n"
        f"Humidity: {main.get('humidity', 'N/A')}%\n"
        f"Wind speed: {wind.get('speed', 'N/A')} m/s"
    )


def search_web(query: str, num_results: int = 3) -> str:
    """Search the web using SerpAPI and return the top results."""
    api_key = os.getenv("SERPAPI_API_KEY", "").strip()
    if not api_key:
        return "Web search access was not provided."

    url = "https://serpapi.com/search.json"
    response = requests.get(
        url,
        params={
            "engine": "google",
            "q": query,
            "api_key": api_key,
            "num": num_results,
        },
        timeout=20,
    )
    if response.status_code != 200:
        return f"Web search request failed: {response.status_code} - {response.text}"

    data = response.json()
    results = []
    for item in data.get("organic_results", [])[:num_results]:
        title = item.get("title", "(no title)")
        snippet = item.get("snippet", "(no snippet)")
        link = item.get("link", item.get("displayed_link", ""))
        results.append(f"{title}\n{snippet}\n{link}")

    if not results:
        return "No web search results were found."

    return "\n\n---\n\n".join(results)


load_pdf_tool = tool("Load PDF Document")(load_pdf_document)
query_pdf_tool = tool("PDF Search")(query_pdf)
weather_tool = tool("OpenWeather")(get_weather)
web_search_tool = tool("Web Search")(search_web)
