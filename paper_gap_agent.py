#!/usr/bin/env python3
"""
PaperGap — Research Gap Identification Agent

Analyzes a scientific field's recent publication landscape, identifies
under-explored subtopics, and recommends specific research questions.

Pipeline:
  1. Field mapping   — fetch top 200 cited papers from OpenAlex
  2. Subtopic clustering — extract & rank subtopics from OpenAlex topics
  3. Trend analysis  — group-by year per subtopic to classify growth
  4. Gap detection   — Nemotron cross-references importance vs. coverage
  5. Question gen    — Nemotron produces actionable research questions
"""

import argparse
import json
import os
import time
from collections import defaultdict
from datetime import date
from typing import Optional

import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ── Configuration ──────────────────────────────────────────────────────────────

OPENALEX_BASE = "https://api.openalex.org"
OPENALEX_EMAIL: str = os.getenv("OPENALEX_EMAIL", "")     # polite pool
NVIDIA_API_KEY: str = os.getenv("NVIDIA_API_KEY", "")
NEMOTRON_MODEL: str = os.getenv(
    "NEMOTRON_MODEL", "nvidia/llama-3.1-nemotron-70b-instruct"
)
NEMOTRON_TEMPERATURE: float = float(os.getenv("NEMOTRON_TEMPERATURE", "0.6"))
NEMOTRON_TOP_P: float = float(os.getenv("NEMOTRON_TOP_P", "0.95"))
NEMOTRON_MAX_TOKENS: int = int(os.getenv("NEMOTRON_MAX_TOKENS", "4096"))
NEMOTRON_ENABLE_THINKING: bool = (
    os.getenv("NEMOTRON_ENABLE_THINKING", "true").strip().lower()
    in {"1", "true", "yes", "on"}
)
NEMOTRON_REASONING_BUDGET: int = int(
    os.getenv("NEMOTRON_REASONING_BUDGET", "8192")
)

# ── Helpers ────────────────────────────────────────────────────────────────────


def _openalex_get(endpoint: str, params: dict) -> dict:
    """Rate-limited GET to the OpenAlex API (polite pool if email is set)."""
    if OPENALEX_EMAIL:
        params = {**params, "mailto": OPENALEX_EMAIL}
    url = f"{OPENALEX_BASE}/{endpoint}"
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    time.sleep(0.12)          # stay well within OpenAlex's 10 req/s limit
    return resp.json()


def _reconstruct_abstract(inverted_index: Optional[dict]) -> str:
    """Convert OpenAlex inverted-index abstract to plain text."""
    if not inverted_index:
        return ""
    positions: list[tuple[int, str]] = [
        (pos, word)
        for word, positions in inverted_index.items()
        for pos in positions
    ]
    return " ".join(w for _, w in sorted(positions))


# ── Step 1 — Field Mapping ─────────────────────────────────────────────────────


def fetch_papers(
    topic: str, year_from: int = 2023, year_to: int = 2026
) -> list[dict]:
    """
    Query OpenAlex for the 200 most-cited papers published between
    year_from and year_to on the given topic.
    """
    print(f"\n[Step 1] Fetching papers for: '{topic}' ({year_from}–{year_to}) …")

    params = {
        "search": topic,
        "filter": f"publication_year:{year_from}-{year_to}",
        "sort": "cited_by_count:desc",
        "per_page": 200,
        "select": (
            "id,title,abstract_inverted_index,"
            "topics,cited_by_count,publication_year"
        ),
    }

    data = _openalex_get("works", params)
    raw = data.get("results", [])

    papers: list[dict] = []
    for r in raw:
        papers.append(
            {
                "id": r.get("id", ""),
                "title": r.get("title", "Untitled"),
                "abstract": _reconstruct_abstract(
                    r.get("abstract_inverted_index")
                ),
                "topics": [
                    {
                        "name": t.get("display_name", ""),
                        "subfield": (
                            t.get("subfield", {}).get("display_name", "")
                            if t.get("subfield")
                            else ""
                        ),
                        "field": (
                            t.get("field", {}).get("display_name", "")
                            if t.get("field")
                            else ""
                        ),
                    }
                    for t in r.get("topics", [])
                ],
                "citations": r.get("cited_by_count", 0),
                "year": r.get("publication_year"),
            }
        )

    top_cites = papers[0]["citations"] if papers else 0
    print(f"  → Retrieved {len(papers)} papers. Top citation count: {top_cites}")
    return papers


# ── Step 2 — Subtopic Clustering ───────────────────────────────────────────────


def cluster_subtopics(papers: list[dict], top_n: int = 8) -> dict:
    """
    Use the OpenAlex subfield tags attached to each paper to identify the
    top_n subtopics ranked by paper count.

    Returns a dict keyed by subtopic name with:
      paper_count, avg_citations, total_citations
    """
    print("\n[Step 2] Clustering subtopics …")

    topic_indices: dict[str, list[int]] = defaultdict(list)
    topic_cites: dict[str, int] = defaultdict(int)

    for i, paper in enumerate(papers):
        seen: set[str] = set()
        for t in paper.get("topics", []):
            # Prefer subfield → topic name (most informative level)
            label = t.get("subfield") or t.get("name", "")
            if label and label not in seen:
                seen.add(label)
                topic_indices[label].append(i)
                topic_cites[label] += paper["citations"]

    ranked = sorted(
        topic_indices.items(), key=lambda kv: len(kv[1]), reverse=True
    )[:top_n]

    subtopics: dict[str, dict] = {}
    for name, indices in ranked:
        count = len(indices)
        avg = topic_cites[name] / count if count else 0.0
        subtopics[name] = {
            "paper_count": count,
            "avg_citations": round(avg, 1),
            "total_citations": topic_cites[name],
        }
        print(f"  • {name}: {count} papers, avg {avg:.0f} citations")

    return subtopics


# ── Step 3 — Trend Analysis ─────────────────────────────────────────────────────


def analyze_trends(
    topic: str,
    subtopic_names: list[str],
    year_from: int = 2021,
    year_to: int = 2026,
) -> dict:
    """
    For each subtopic (up to 6), query the OpenAlex group-by endpoint to get
    per-year publication counts and classify the trend as growing / stable /
    declining.
    """
    print("\n[Step 3] Analysing publication trends …")

    trends: dict[str, dict] = {}

    for subtopic in subtopic_names[:6]:
        params = {
            "search": f"{topic} {subtopic}",
            "filter": f"publication_year:{year_from}-{year_to}",
            "group_by": "publication_year",
        }
        try:
            data = _openalex_get("works", params)
            counts_by_year: dict[str, int] = {
                item["key"]: item["count"]
                for item in data.get("group_by", [])
            }

            years = sorted(counts_by_year)
            if len(years) >= 3:
                recent = sum(counts_by_year.get(y, 0) for y in years[-2:])
                older = sum(counts_by_year.get(y, 0) for y in years[:-2])
                ratio = recent / older if older else float("inf")
                if ratio > 1.3:
                    trend = "growing"
                elif ratio < 0.8:
                    trend = "declining"
                else:
                    trend = "stable"
            else:
                trend = "insufficient data"

            trends[subtopic] = {"counts_by_year": counts_by_year, "trend": trend}
            print(f"  • {subtopic}: {trend}  {counts_by_year}")

        except Exception as exc:
            print(f"  ! Trend fetch failed for '{subtopic}': {exc}")
            trends[subtopic] = {"counts_by_year": {}, "trend": "unknown"}

    return trends


# ── Steps 4 & 5 — Gap Detection + Question Generation ─────────────────────────


def detect_gaps_and_generate_questions(
    topic: str,
    papers: list[dict],
    subtopics: dict,
    trends: dict,
) -> str:
    """
    Feeds the landscape summary to Nemotron, which reasons about:
      - Which subtopics are over-vs-under represented
      - Specific research gaps (high demand, low supply)
      - 2–3 actionable research questions per gap
      - Suggested methodological approaches citing foundational papers
    """
    print("\n[Steps 4 & 5] Running Nemotron gap-detection & question generation …")

    if not NVIDIA_API_KEY:
        raise ValueError(
            "NVIDIA_API_KEY is not set. Add it to your .env file.\n"
            "Get a free key at https://build.nvidia.com"
        )

    client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=NVIDIA_API_KEY,
    )

    # Top-20 papers as compact context for the LLM
    top_papers = sorted(papers, key=lambda p: p["citations"], reverse=True)[:20]
    papers_block = "\n".join(
        f'- "{p["title"]}" ({p["year"]}, {p["citations"]} citations)'
        for p in top_papers
    )

    subtopics_block = json.dumps(subtopics, indent=2)
    trends_block = json.dumps(
        {
            k: {"trend": v["trend"], "yearly_counts": v["counts_by_year"]}
            for k, v in trends.items()
        },
        indent=2,
    )

    system_prompt = (
        "You are an expert research strategist with deep experience in "
        "systematic literature analysis and research design. "
        "Your role is to identify genuine, high-value research gaps and "
        "generate precise, actionable research questions. "
        "Think rigorously step-by-step before presenting conclusions."
    )

    user_prompt = f"""## Research Field
{topic}

## Top 20 Most-Cited Papers (past ~3 years)
{papers_block}

## Subtopic Landscape (publication volume & citations)
```json
{subtopics_block}
```

## Publication Trends by Subtopic
```json
{trends_block}
```

---

Please produce a structured **Research Gap Report** by following these steps:

### Step 1 — Landscape Synthesis
Summarise what the high-citation subtopics reveal about community priorities. \
Which problems are the field investing in heavily?

### Step 2 — Coverage vs. Importance Matrix
For each subtopic, assess:
- **Importance** (proxy: average citations)
- **Coverage** (proxy: paper count and trend)

Flag subtopics where importance is high but coverage is low or declining — \
these are candidate gaps.

### Step 3 — Research Gap Identification
Identify **3–5 specific research gaps**. For each gap state:
- Gap name & one-sentence description
- Evidence: which metric combination signals under-exploration
- Why it matters: potential impact if addressed

### Step 4 — Research Questions
For each gap, propose **2–3 specific, answerable research questions** that:
- Can realistically be addressed in a single study
- Have not been directly answered by the top-cited papers listed above
- Are concrete (name datasets, populations, or systems where relevant)

### Step 5 — Methodological Roadmap
For each gap, suggest:
- 1–2 methodological approaches (e.g. meta-analysis, RCT, benchmark study, \
systematic review, novel model)
- 1–2 foundational papers from the list above that a researcher should \
build upon

Format the entire output as clean Markdown with clear `##` and `###` headers."""

    response = client.chat.completions.create(
        model=NEMOTRON_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=NEMOTRON_TEMPERATURE,
        top_p=NEMOTRON_TOP_P,
        max_tokens=NEMOTRON_MAX_TOKENS,
        extra_body={
            "chat_template_kwargs": {"enable_thinking": NEMOTRON_ENABLE_THINKING},
            "reasoning_budget": NEMOTRON_REASONING_BUDGET,
        },
    )

    content = response.choices[0].message.content
    if content is None:
        return ""
    return content


# ── Agentic Loop ───────────────────────────────────────────────────────────────


def run_paper_gap_agent(
    topic: str, year_from: int = 2023, year_to: int = 2026
) -> str:
    """
    Execute the full PaperGap pipeline and return the Markdown report string.
    The report is also written to gap_report_<topic>.md in the working directory.
    """
    result = run_paper_gap_pipeline(topic, year_from, year_to)
    return result["report_body"]


def run_paper_gap_pipeline(
    topic: str, year_from: int = 2023, year_to: int = 2026
) -> dict:
    """
    Execute the full PaperGap pipeline and return structured outputs for UI use.

    Returns:
      topic, year_from, year_to, papers, subtopics, trends, report_body, out_path
    """
    header = "PaperGap — Research Gap Identification Agent"
    print(f"\n{'='*60}\n  {header}\n  Topic : {topic}\n{'='*60}")

    # ── Step 1
    papers = fetch_papers(topic, year_from, year_to)
    if not papers:
        raise ValueError("No papers found for the specified topic and date range.")

    # ── Step 2
    subtopics = cluster_subtopics(papers)
    if not subtopics:
        raise ValueError("Could not extract subtopics from the retrieved papers.")

    # ── Step 3
    # Extend trend window two years back to capture trajectory
    trends = analyze_trends(topic, list(subtopics.keys()), year_from - 2, year_to)

    # ── Steps 4 & 5
    report_body = detect_gaps_and_generate_questions(
        topic, papers, subtopics, trends
    )

    # ── Persist report
    safe = topic.replace(" ", "_").replace("/", "-")[:50]
    reports_dir = "reports"
    os.makedirs(reports_dir, exist_ok=True)
    out_path = os.path.join(reports_dir, f"gap_report_{safe}.md")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(f"# PaperGap Report: {topic}\n\n")
        fh.write(
            f"*Generated {date.today()} · {len(papers)} papers analysed*\n\n---\n\n"
        )
        fh.write(report_body)

    print(f"\n✓ Report saved → {out_path}")

    return {
        "topic": topic,
        "year_from": year_from,
        "year_to": year_to,
        "papers": papers,
        "subtopics": subtopics,
        "trends": trends,
        "report_body": report_body,
        "out_path": out_path,
    }


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PaperGap — Research Gap Identification Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python paper_gap_agent.py 'federated learning in healthcare'\n"
            "  python paper_gap_agent.py 'large language models in education' "
            "--year-from 2022 --year-to 2026\n"
        ),
    )
    parser.add_argument(
        "topic",
        nargs="?",
        default="federated learning in healthcare",
        help="Research topic to analyse (default: 'federated learning in healthcare')",
    )
    parser.add_argument(
        "--year-from",
        type=int,
        default=2023,
        metavar="YEAR",
        help="Start year for paper search (default: 2023)",
    )
    parser.add_argument(
        "--year-to",
        type=int,
        default=2026,
        metavar="YEAR",
        help="End year for paper search (default: 2026)",
    )
    args = parser.parse_args()

    report = run_paper_gap_agent(args.topic, args.year_from, args.year_to)

    print(f"\n{'='*60}")
    print("RESEARCH GAP REPORT")
    print(f"{'='*60}\n")
    print(report)
