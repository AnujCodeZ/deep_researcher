
"""Research Utilities and Tools"""

from pathlib import Path
from datetime import datetime
from typing_extensions import Annotated, List, Literal

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool, InjectedToolArg
from tavily import TavilyClient

from deep_research.state_research import Summary
from deep_research.prompts import summarize_webpage_prompt

import os
from dotenv import load_dotenv

load_dotenv()

# ===== UTILITIES =====

def get_today_str() -> str:
    """Get the current date in a human-readable format."""
    return datetime.now().strftime("%a, %-d %b, %Y")

def get_current_dir() -> Path:
    """Get the current working directory."""
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd()


# ===== CONFIGURATION =====

summarization_model = ChatOllama(model="gpt-oss", format="json")
tavily_client = TavilyClient()

# ===== SEARCH FUNCTIONS =====

def tavily_search_multiple(
    search_queries: List[str],
    max_results: int = 3,
    topic: Literal["general", "finance", "news"] = "general",
    include_raw_content: bool = True
) -> List[dict]:
    """Perform search using Tavily API for multiple queries.

    Args:
        search_queries (List[str]): List of search queries to perform.
        max_results (int, optional): Maximum number of results per query. Defaults to 3.
        topic (Literal["general", "finance", "news"], optional): Topic to filter search results. Defaults to "general".
        include_raw_content (bool, optional): Whether to include raw content in search results. Defaults to True.

    Returns:
        List[dict]: List of search results with metadata.
    """

    search_docs = []
    for query in search_queries:
        result = tavily_client.search(
            query=query,
            max_results=max_results,
            topic=topic,
            include_raw_content=include_raw_content
        )
        search_docs.append(result)

    return search_docs

def summarize_webpage_content(webpage_content: str) -> str:
    """Summarize webpage content using the configured summarization model.

    Args:
        webpage_content (str): The content of the webpage to summarize.

    Returns:
        str: Formatted summary of the webpage content with key excerpts.
    """
    try:
        structured_model = summarization_model.with_structured_output(Summary)

        summary = structured_model.invoke(
            [
                HumanMessage(content=summarize_webpage_prompt.format(
                    webpage_content=webpage_content,
                    date=get_today_str()
                ))
            ]
        )

        formatted_summary = (
            f"<summary>\n{summary.summary}\n</summary>\n\n"
            f"<key_excerpts>\n{'\n'.join(summary.key_excerpts)}\n</key_excerpts>"
        )
        return formatted_summary
    except Exception as e:
        return f"Error summarizing webpage: {str(e)}"

def deduplicate_search_results(search_results: List[dict]) -> dict:
    """Deduplicate search results by URL to avoid processing duplicate content.

    Args:
        search_results: List of search result dictionaries

    Returns:
        Dictionary mapping URLs to unique results
    """
    unique_results = {}

    for response in search_results:
        for result in response['results']:
            url = result['url']
            if url not in unique_results:
                unique_results[url] = result

    return unique_results

def process_search_results(unique_results: dict) -> dict:
    """Process search results by summarizing content where available.

    Args:
        unique_results (dict): Dictionary mapping URLs to unique search results.

    Returns:
        dict: Dictionary with processed search results.
    """
    summarized_results = {}

    for url, result in unique_results.items():
        # Use existing content if no raw content for summarization
        if not result.get("raw_content"):
            content = result['content']
        else:
            # Summarize raw content for better processing
            content = summarize_webpage_content(result['raw_content'])

        summarized_results[url] = {
            'title': result['title'],
            'content': content
        }

    return summarized_results

def format_search_output(summarized_results: dict) -> str:
    """Format search results into a well-structured string output.

    Args:
        summarized_results: Dictionary of processed search results

    Returns:
        Formatted string of search results with clear source separation
    """
    if not summarized_results:
        return "No valid search results found. Please try different search queries or use a different search API."

    formatted_output = "Search results: \n\n"

    for i, (url, result) in enumerate(summarized_results.items(), 1):
        formatted_output += f"\n\n--- SOURCE {i}: {result['title']} ---\n"
        formatted_output += f"URL: {url}\n\n"
        formatted_output += f"SUMMARY:\n{result['content']}\n\n"
        formatted_output += "-" * 80 + "\n"

    return formatted_output

# ===== RESEARCH TOOLS =====

@tool(parse_docstring=True)
def tavily_search(
    query: str,
    max_results: Annotated[int, InjectedToolArg] = 3,
    topic: Annotated[Literal["general", "finance", "news"], InjectedToolArg] = "general",
) -> str:
    """Fetch results from Tavily search API with content summarization.

    Args:
        query (str): A single search query to execute
        max_results (int, optional): Maximum number of results to return. Defaults to 3.
        topic (Literal["general", "finance", "news"], optional): Topic to filter search results. Defaults to "general".

    Returns:
        str: Formatted string of search results with summaries.
    """

    search_results = tavily_search_multiple(
        [query],
        max_results=max_results,
        topic=topic,
        include_raw_content=True
    )

    unique_results = deduplicate_search_results(search_results)

    summarized_results = process_search_results(unique_results)

    return format_search_output(summarized_results)

@tool(parse_docstring=True)
def think_tool(reflection: str) -> str:
    """Tool for strategic reflection on research progress and decision-making.

    Use this tool after each search to analyze results and plan next steps systematically.
    This creates a deliberate pause in the research workflow for quality decision-making.

    When to use:
    - After receiving search results: What key information did I find?
    - Before deciding next steps: Do I have enough to answer comprehensively?
    - When assessing research gaps: What specific information am I still missing?
    - Before concluding research: Can I provide a complete answer now?

    Reflection should address:
    1. Analysis of current findings - What concrete information have I gathered?
    2. Gap assessment - What crucial information is still missing?
    3. Quality evaluation - Do I have sufficient evidence/examples for a good answer?
    4. Strategic decision - Should I continue searching or provide my answer?

    Args:
        reflection: Your detailed reflection on research progress, findings, gaps, and next steps

    Returns:
        Confirmation that reflection was recorded for decision-making
    """
    return f"Reflection recorded: {reflection}"

