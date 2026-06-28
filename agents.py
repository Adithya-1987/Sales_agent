"""Two-agent sales follow-up pipeline.

process_call(customer, transcript) runs, in order:
  1. recall_memory(customer)          -- pull everything known so far
  2. Analyst (ask_ai)                 -- find the REAL current blocker + people
  3. Writer  (ask_ai)                 -- draft a personalized follow-up email
  4. save_memory(customer, new_facts) -- persist this call's facts for next time
  5. return {"email", "analysis"}

Every reasoning step uses the real ask_ai (cascadeflow + Groq). There is NO
hardcoded / simulated fallback path. Memory and routing come from teammates'
modules; this file only imports and calls them.
"""

import re

from memory import recall_memory, save_memory
from runtime import ask_ai


def _strip_think(text: str) -> str:
    """Remove qwen-style <think>...</think> reasoning blocks from model output."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _analyst_prompt(customer: str, transcript: str, memory: str) -> str:
    return f"""You are a senior B2B sales analyst reviewing a sales call.

CUSTOMER: {customer}

WHAT WE ALREADY KNOW ABOUT THIS CUSTOMER (from prior calls):
{memory or "(nothing yet - this is the first call)"}

TRANSCRIPT OF THE CALL JUST FINISHED:
{transcript}

Analyze this call. Be specific and concrete - cite details from the transcript.
Answer these exactly:
1. REAL CURRENT BLOCKER: What is the single most important thing standing
   between us and closing the deal RIGHT NOW? (It may have changed since
   earlier calls - identify the *current* one, not an old one.)
2. KEY PEOPLE: Who is involved, and who is the true decision-maker / approver?
3. NEXT EMAIL FOCUS: What is the one thing the follow-up email must address to
   move this deal forward?

Keep it tight - a few sentences per point."""


def _writer_prompt(customer: str, analysis: str, memory: str) -> str:
    return f"""You are an expert sales rep writing a follow-up email to {customer}.

CONTEXT WE KNOW ABOUT THIS CUSTOMER:
{memory or "(first contact)"}

ANALYSIS OF THE CALL THAT JUST HAPPENED:
{analysis}

Write a SHORT follow-up email (120-160 words, plain text - NO tables, NO
markdown formatting) that directly addresses the REAL current blocker identified
above. Reference the specific points and people from this call - it must read as
written for THIS conversation, not a template. Warm, professional, action-
oriented, with one clear next step.

Output ONLY the email: a "Subject:" line then the body. No preamble, no
commentary, no reasoning."""


def _facts_prompt(customer: str, transcript: str, analysis: str) -> str:
    return f"""Extract durable facts about the customer {customer} from this call,
to remember for future calls.

ANALYSIS:
{analysis}

TRANSCRIPT:
{transcript}

List 3-6 short factual bullet points: the current blocker, key people and roles,
budget/pricing status, timeline, and what was resolved or still open. State them
as plain facts about {customer}. No commentary, just the bullets."""


def process_call(customer: str, transcript: str) -> dict:
    """Run the full recall -> analyze -> write -> save pipeline for one call."""
    # 1. Recall everything known about this customer BEFORE analyzing.
    memory = recall_memory(customer)

    # 2. Analyst: find the real current blocker, people, and email focus.
    analysis = _strip_think(ask_ai(_analyst_prompt(customer, transcript, memory)))

    # 3. Writer: draft the personalized follow-up email.
    email = _strip_think(ask_ai(_writer_prompt(customer, analysis, memory)))

    # 4. Save this call's key facts AFTER writing, so the next call recalls them.
    new_facts = _strip_think(ask_ai(_facts_prompt(customer, transcript, analysis)))
    save_memory(customer, new_facts)

    # 5. Return both for the UI.
    return {"email": email, "analysis": analysis}


if __name__ == "__main__":
    CUSTOMER = "Acme Corp"
    with open("data/call1.txt", "r") as f:
        transcript = f.read()

    print(f"=== process_call({CUSTOMER!r}, data/call1.txt) ===\n")
    result = process_call(CUSTOMER, transcript)

    print("----- ANALYSIS -----")
    print(result["analysis"])
    print("\n----- EMAIL -----")
    print(result["email"])
