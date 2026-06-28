# Sales Follow-up Agent

An AI agent that reads sales call transcripts, remembers what each customer
cares about across calls, figures out the real blocker, and drafts a
personalized follow-up email that gets sharper every call.

Built with persistent memory (Hindsight) and runtime model routing (cascadeflow).

## How it works
A salesperson has several calls with a customer over time. After each call,
the agent recalls everything known about that customer, two agents analyze
and draft a follow-up, and new facts are saved back to memory — so call 5
is far smarter than call 1.

## Architecture
- memory.py — Hindsight memory: recall_memory(customer), save_memory(customer, notes)
- runtime.py — cascadeflow routing: ask_ai(prompt) (cheap model first, escalate when needed, full decision log)
- agents.py — two CrewAI agents: Analyst (finds the real blocker) then Writer (drafts the email)
- app.py — Streamlit demo: shows the email, the growing memory, and the model-routing log
- data/ — sample call transcripts

## Run
    pip install -r requirements.txt
    streamlit run app.py

## Tech
- Hindsight — persistent agent memory: https://hindsight.vectorize.io/
- cascadeflow — runtime intelligence: https://docs.cascadeflow.ai/
- CrewAI, Groq, Streamlit
