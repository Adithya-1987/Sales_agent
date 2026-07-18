# Sales Follow-up Agent

> An AI agent that reads sales-call transcripts, remembers what each customer cares about **across calls**, identifies the real current blocker, and drafts a personalized follow-up email that gets sharper every call.

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/python-3.11%2B-blue.svg">
  <img alt="Streamlit" src="https://img.shields.io/badge/UI-Streamlit-ff4b4b.svg">
  <img alt="CrewAI" src="https://img.shields.io/badge/agents-CrewAI-2b6cb0.svg">
  <img alt="Status" src="https://img.shields.io/badge/status-demo-orange.svg">
</p>

The agent combines **persistent cross-call memory** ([Hindsight](https://hindsight.vectorize.io/)) with **runtime model routing** ([cascadeflow](https://docs.cascadeflow.ai/)) so call 5 is meaningfully smarter — and cheaper to run — than call 1.

---

## Table of Contents

- [Why it exists](#why-it-exists)
- [How it works](#how-it-works)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Running the app](#running-the-app)
- [Module self-tests](#module-self-tests)
- [Tech stack](#tech-stack)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Why it exists

A salesperson has several calls with a customer over weeks. Details pile up — who the decision-maker is, the budget, the real objection, what got resolved last time. Most follow-up emails ignore that history and read like a template.

This agent doesn't. After every call it:

1. **Recalls** everything known about the customer so far.
2. **Analyzes** the new transcript in that context to find the *current* blocker (blockers move — the one from call 1 is rarely the one from call 4).
3. **Writes** a short, personal follow-up email addressing that specific blocker and the specific people on the call.
4. **Saves** the new durable facts back to memory, so the next call starts smarter.

Every reasoning step runs through a real model call — there is **no hardcoded or simulated fallback path**.

---

## How it works

```
process_call(customer, transcript)
        │
        ├─ 1. recall_memory(customer)      → pull everything known so far   (Hindsight)
        ├─ 2. Analyst  ask_ai(...)         → find the REAL current blocker  (cascadeflow → Groq)
        ├─ 3. Writer   ask_ai(...)         → draft the follow-up email      (cascadeflow → Groq)
        ├─ 4. Facts    ask_ai(...) ─┐
        │                           └─ save_memory(customer, facts)         (Hindsight)
        └─ 5. return { email, analysis }
```

- **Memory is tagged per customer.** All customers share one Hindsight bank (`acme-demo-live`); each customer is isolated inside it by a `customer:<slug>` tag and strict tag-matched recall, so memories never bleed across customers.
- **Model routing is adaptive.** cascadeflow tries a cheap drafter model first (`qwen/qwen3-32b`), and escalates to a stronger verifier (`openai/gpt-oss-120b`) only when a quality gate (threshold `0.72`) isn't met. Every decision — model used, latency, whether it escalated, and why — is logged to `decisions.json` and surfaced in the UI.

---

## Architecture

| File | Responsibility |
| --- | --- |
| [`memory.py`](memory.py) | Hindsight persistent memory. `recall_memory(customer)` / `save_memory(customer, notes)`. Per-customer tag isolation; client calls serialized through a dedicated worker thread to stay compatible with Streamlit's asyncio loop. |
| [`runtime.py`](runtime.py) | cascadeflow model routing. `ask_ai(prompt)` runs cheap-model-first with quality-gated escalation over Groq. Full decision log written to `decisions.json`; `get_decisions()` exposes it. |
| [`agents.py`](agents.py) | The two-agent pipeline. `process_call(customer, transcript)` orchestrates recall → Analyst → Writer → save. |
| [`app.py`](app.py) | Streamlit UI. Pick a call, process it, and watch the email, the growing memory, and the model-routing/cost log. |
| [`data/`](data/) | Sample call transcripts (`call1.txt` … `call5.txt`). |

---

## Project structure

```
Sales_agent/
├── agents.py            # two-agent pipeline: recall → analyze → write → save
├── runtime.py           # cascadeflow model routing + decision log
├── memory.py            # Hindsight persistent per-customer memory
├── app.py               # Streamlit demo UI
├── data/
│   ├── call1.txt        # sample transcripts, one customer across 5 calls
│   └── … call5.txt
├── requirements.txt     # pinned dependencies
├── .env.example         # required environment variables
└── README.md
```

---

## Prerequisites

- **Python 3.11+**
- A **[Groq](https://console.groq.com/)** API key (free tier is sufficient — both routed models run on Groq).
- A **[Hindsight](https://hindsight.vectorize.io/)** API key and base URL.

---

## Installation

```bash
git clone https://github.com/Adithya-1987/Sales_agent.git
cd Sales_agent

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

---

## Configuration

Copy the example env file and fill in your credentials:

```bash
cp .env.example .env
```

The app reads the following variables (via `python-dotenv`). **All three are required** — `memory.py` refuses to start without the Hindsight pair, and `runtime.py` without the Groq key:

| Variable | Required | Used by | Description |
| --- | --- | --- | --- |
| `GROQ_API_KEY` | ✅ | `runtime.py` | Groq API key powering both routed models. |
| `HINDSIGHT_API_KEY` | ✅ | `memory.py` | Hindsight API key. |
| `HINDSIGHT_BASE_URL` | ✅ | `memory.py` | Base URL of your Hindsight instance. |

Example `.env`:

```dotenv
GROQ_API_KEY=your_groq_key_here
HINDSIGHT_API_KEY=your_hindsight_key_here
HINDSIGHT_BASE_URL=https://your-hindsight-instance
```

> **Note:** `.env` is git-ignored — never commit real keys. `decisions.json` is also git-ignored; it's a runtime artifact regenerated on each run.

---

## Running the app

```bash
streamlit run app.py
```

Then in the browser:

1. Select a call (1–5) and click **Process This Call**.
2. Watch three panels update:
   - **Generated follow-up email** (plus the analyst notes behind it).
   - **Memory panel** — the customer context, and how it grew call by call.
   - **Model routing** — per-call model, latency, escalation, and reason, with totals.

Process the calls **in order (1 → 5)** to see memory compound and the emails sharpen.

---

## Module self-tests

Each core module runs standalone for quick verification without the UI:

```bash
python memory.py     # saves + recalls memory for two customers, proves isolation
python runtime.py    # runs easy→hard prompts to show cascade routing + a forced escalation
python agents.py     # runs the full pipeline on data/call1.txt
```

---

## Tech stack

| Layer | Technology |
| --- | --- |
| Persistent memory | [Hindsight](https://hindsight.vectorize.io/) |
| Runtime model routing | [cascadeflow](https://docs.cascadeflow.ai/) |
| Agent orchestration | [CrewAI](https://www.crewai.com/) |
| Model inference | [Groq](https://groq.com/) — `qwen/qwen3-32b` (drafter), `openai/gpt-oss-120b` (verifier) |
| UI | [Streamlit](https://streamlit.io/) |

---

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `RuntimeError: HINDSIGHT_API_KEY and HINDSIGHT_BASE_URL must be set in .env` | Missing Hindsight config — set both in `.env`. |
| `ValueError: GROQ_API_KEY not found in environment variables` | `GROQ_API_KEY` missing from `.env`. |
| `[ask_ai error: ...]` in the output | The model call failed after retries (rate limit / network). Re-run; check your Groq quota. |
| `Timeout context manager should be used inside a task` | Hindsight client called off its worker thread — already handled in `memory.py`; ensure you're on the pinned `hindsight-client` version. |
| Empty memory panel | Process **Call 1** first; memory builds from an empty bank. |

---

## License

No license file is currently included. Add one before distributing or open-sourcing this project.
