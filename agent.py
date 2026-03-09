import os
import requests
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage


# ── Serper Web Search ────────────────────────────────────────────────────────

def serper_search(query: str, num_results: int = 6) -> list:
    """Search the web using Serper API (free tier: 2500 queries/month)."""
    api_key = os.environ.get("SERPER_API_KEY")
    if not api_key:
        return [{
            "title": "SERPER_API_KEY Missing",
            "snippet": "Set SERPER_API_KEY in your HuggingFace Space secrets to enable real web search.",
            "link": "https://serper.dev"
        }]

    url = "https://google.serper.dev/search"
    headers = {"X-API-Key": api_key, "Content-Type": "application/json"}
    payload = {"q": query, "num": num_results}

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=10)
        response.raise_for_status()
        data = response.json()
        results = []
        for item in data.get("organic", []):
            results.append({
                "title": item.get("title", ""),
                "snippet": item.get("snippet", ""),
                "link": item.get("link", "")
            })
        return results
    except Exception as e:
        return [{"title": "Search Error", "snippet": str(e), "link": ""}]


def build_search_queries(topic: str, llm) -> list:
    """Use LLM to generate 4 targeted search queries for a research topic."""
    prompt = f"""You are a research strategist. Given this topic: "{topic}"

Generate exactly 4 search queries that together would give comprehensive coverage of this topic.
Focus on: current state, key challenges, recent developments, and future outlook.

Return ONLY the 4 queries, one per line, no numbering, no extra text."""

    response = llm.invoke([HumanMessage(content=prompt)])
    queries = [q.strip() for q in response.content.strip().split("\n") if q.strip()]
    return queries[:4]


def synthesize_report(topic: str, search_results: list, llm) -> str:
    """Use LLM to synthesize multiple search results into a structured research report."""
    context_parts = []
    for i, result in enumerate(search_results):
        if result.get("snippet"):
            context_parts.append(
                f"[Source {i+1}] {result['title']}\n{result['snippet']}\nURL: {result['link']}"
            )
    context = "\n\n".join(context_parts)

    system = """You are an expert research analyst. Synthesize raw search results 
into a high-quality, structured research report. Be precise, cite sources by number, 
and organize information clearly. Do not fabricate information not in the sources."""

    user_prompt = f"""Research Topic: {topic}

Search Results:
{context}

Write a comprehensive research report with these exact sections:

## Executive Summary
[2-3 sentences capturing the core finding]

## Key Findings
[4-6 bullet points of the most important facts from sources]

## Current State & Context
[1-2 paragraphs on where things stand today]

## Key Challenges & Considerations
[Numbered list of main challenges or debates]

## Trends & Future Outlook
[What developments are emerging or expected]

## Conclusion
[1 paragraph synthesis]

Use [Source N] citations where relevant. Be analytical, not just descriptive."""

    response = llm.invoke([
        SystemMessage(content=system),
        HumanMessage(content=user_prompt)
    ])
    return response.content


# ── Main Agent Orchestrator ──────────────────────────────────────────────────

def run_research_agent(topic: str, progress=None) -> dict:
    """Full research pipeline: plan → search → synthesize."""
    groq_api_key = os.environ.get("GROQ_API_KEY")
    if not groq_api_key:
        return {
            "report": "",
            "sources": [],
            "error": "GROQ_API_KEY not set. Add it to your HuggingFace Space secrets."
        }

    llm = ChatGroq(
        api_key=groq_api_key,
        model_name="llama-3.3-70b-versatile",
        temperature=0.2,
        max_tokens=4096
    )

    try:
        if progress:
            progress(0.2, desc="Planning search queries...")
        queries = build_search_queries(topic, llm)

        if progress:
            progress(0.4, desc=f"Searching {len(queries)} queries...")
        all_results = []
        sources = []

        for query in queries:
            results = serper_search(query, num_results=4)
            all_results.extend(results)
            for r in results:
                if r.get("link") and r["link"] not in sources:
                    sources.append(r["link"])

        seen_links = set()
        unique_results = []
        for r in all_results:
            if r["link"] not in seen_links:
                unique_results.append(r)
                seen_links.add(r["link"])

        if progress:
            progress(0.7, desc="Synthesizing report...")
        report = synthesize_report(topic, unique_results[:16], llm)

        if progress:
            progress(1.0, desc="Done.")

        return {"report": report, "sources": sources[:10], "error": None}

    except Exception as e:
        return {"report": "", "sources": [], "error": str(e)}
