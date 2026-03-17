import os
from dotenv import load_dotenv
from tavily import TavilyClient
load_dotenv()


def search_tavily(query: str, max_results: int = 5) -> str:
    """Search the web using the Tavily API (optimised for agents)."""

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return "Error: TAVILY_API_KEY is not set in the environment."

    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(query=query, max_results=max_results)
        results = response.get("results", [])
        if not results:
            return f"No results found for: {query}"

        formatted = []
        for i, r in enumerate(results, 1):
            title = r.get("title", "No title")
            content = r.get("content", "No content")
            url = r.get("url", "")
            formatted.append(f"[{i}] {title}\n    {content}\n    Source: {url}")
        return "\n\n".join(formatted)

    except Exception as e:
        return f"Tavily search error: {e}"


def search(query: str, max_results: int = 5) -> str:
    """Search the web using the Tavily API."""
    return search_tavily(query, max_results)


TOOLS = {
    "Search": search,
}
