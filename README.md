# PaperGap — Research Gap Identification Agent

An agent that analyses a scientific field's recent publication landscape,
identifies under-explored subtopics, and recommends specific research
questions worth pursuing.

---

## How it works

The agent runs a five-step pipeline:

| Step | Name | What happens |
|------|------|-------------|
| 1 | **Field mapping** | Queries OpenAlex for the 200 most-cited papers from the last ~3 years, capturing titles, abstracts, topics, and citation counts |
| 2 | **Subtopic clustering** | Uses OpenAlex's built-in topic/subfield classification to identify 5–8 major subtopics and their relative publication volumes |
| 3 | **Trend analysis** | Queries the OpenAlex `group_by=publication_year` endpoint per subtopic to classify each as growing / stable / declining |
| 4 | **Gap detection** | Feeds the landscape summary to Nemotron, which cross-references high-citation (important) subtopics against low-publication-count (under-explored) subtopics |
| 5 | **Question generation** | Nemotron generates 2–3 specific, actionable research questions per gap and suggests methodological approaches citing foundational papers |

The final report is printed to the terminal **and** saved as a Markdown file
(`gap_report_<topic>.md`) in the working directory.

---

## Setup

### 1. Clone / navigate to this directory

```bash
cd Research-gap
```

### 2. Install dependencies

**Option A — conda (recommended if Anaconda/Miniconda is installed)**

```bash
conda activate base               # or your preferred environment
pip install -r requirements.txt
```

**Option B — standard virtual environment**

```bash
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure your API keys

```bash
cp .env.example .env
```

Open `.env` and fill in:

| Variable | Required | Description |
|----------|----------|-------------|
| `NVIDIA_API_KEY` | **Yes** | Get a free key at [build.nvidia.com](https://build.nvidia.com) |
| `OPENALEX_EMAIL` | No | Your email — enables OpenAlex's polite pool (higher rate limits) |
| `NEMOTRON_MODEL` | No | Model name (see `.env.example` for options; default is `nvidia/llama-3.1-nemotron-70b-instruct`) |
| `NEMOTRON_TEMPERATURE` | No | Sampling temperature (default `0.6`) |
| `NEMOTRON_TOP_P` | No | Nucleus sampling (default `0.95`) |
| `NEMOTRON_MAX_TOKENS` | No | Max response tokens (default `4096`) |
| `NEMOTRON_ENABLE_THINKING` | No | Enables reasoning template mode (default `true`) |
| `NEMOTRON_REASONING_BUDGET` | No | Reasoning token budget (default `8192`) |

---

## Usage

```bash
# Default topic
python paper_gap_agent.py

# Custom topic
python paper_gap_agent.py "transformer models for protein folding"

# Custom topic with explicit year range
python paper_gap_agent.py "large language models in education" --year-from 2022 --year-to 2026
```

### Web UI (Streamlit)

```bash
streamlit run ui_app.py
```

Then open the local URL shown in terminal (usually `http://localhost:8501`).

The UI now includes interactive visual reports:
- Subtopic coverage bar chart
- Publication trend line chart
- Coverage vs importance gap scatter chart
- Sun-planets gap system view
- Subtopic data table and report export

### CLI options

```
positional arguments:
  topic          Research topic to analyse
                 (default: "federated learning in healthcare")

optional arguments:
  --year-from    Start year for paper search (default: 2023)
  --year-to      End year for paper search  (default: 2026)
```

---

## Output

A Markdown report is saved to `gap_report_<topic>.md` containing:

- **Landscape Synthesis** — what the community is working on
- **Coverage vs. Importance Matrix** — which subtopics are over/under-explored
- **Research Gap Identification** — 3–5 named gaps with evidence
- **Research Questions** — 2–3 actionable questions per gap
- **Methodological Roadmap** — suggested methods + foundational papers to build upon

---

## Data sources

| Source | Details |
|--------|---------|
| [OpenAlex](https://openalex.org) | 250M+ scholarly works, completely free, no auth required, CC0 licence |
| [NVIDIA Nemotron](https://build.nvidia.com/explore/reasoning) | Reasoning-optimised LLM for gap analysis and question generation |

---

## Project structure

```
Research-gap/
├── paper_gap_agent.py   # Main agent — all five pipeline steps
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
└── README.md            # This file
```

---

## Example topics

```bash
python paper_gap_agent.py "federated learning in healthcare"
python paper_gap_agent.py "diffusion models for drug discovery"
python paper_gap_agent.py "RAG retrieval augmented generation"
python paper_gap_agent.py "graph neural networks for materials science"
python paper_gap_agent.py "reinforcement learning from human feedback"
```
