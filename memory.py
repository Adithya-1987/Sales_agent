"""Persistent memory for the sales agent, backed by Hindsight.

All customers share a single Hindsight memory bank (``acme-demo-live``). Each
customer's memories are kept separate *within* that bank by tagging every
memory with ``customer:<slug>`` and filtering recalls by the same tag.

Public API:
    save_memory(customer, notes)  -> store notes about a customer
    recall_memory(customer)       -> return everything known about a customer
"""

import atexit
import os
import re
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from hindsight_client import Hindsight

load_dotenv()

BANK_ID = "acme-demo-live"

_API_KEY = os.getenv("HINDSIGHT_API_KEY")
_BASE_URL = os.getenv("HINDSIGHT_BASE_URL")

if not _API_KEY or not _BASE_URL:
    raise RuntimeError(
        "HINDSIGHT_API_KEY and HINDSIGHT_BASE_URL must be set in .env"
    )

_client = Hindsight(base_url=_BASE_URL, api_key=_API_KEY)
_bank_ready = False

# Hindsight's sync client drives aiohttp on its own event loop internally.
# Calling it from Streamlit's script thread (which already has a running asyncio
# loop) raises "RuntimeError: Timeout context manager should be used inside a
# task". Routing every client call through one dedicated worker thread -- which
# has no running loop -- avoids that. A single worker keeps calls serialized and
# lets the client reuse one loop safely.
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hindsight")


def _call(fn, *args, **kwargs):
    """Run a Hindsight client call in the dedicated worker thread."""
    return _executor.submit(fn, *args, **kwargs).result()


def _shutdown() -> None:
    try:
        _call(_client.close)
    except Exception:
        pass
    _executor.shutdown(wait=False)


# Release the underlying aiohttp connection pool on exit.
atexit.register(_shutdown)


def _customer_tag(customer: str) -> str:
    """Stable, readable tag that isolates one customer inside the bank."""
    slug = re.sub(r"[^a-z0-9]+", "-", customer.strip().lower()).strip("-")
    return f"customer:{slug}"


def _ensure_bank() -> None:
    """Make sure the shared bank exists. Safe to call repeatedly."""
    global _bank_ready
    if _bank_ready:
        return
    try:
        _call(
            _client.create_bank,
            bank_id=BANK_ID,
            name="Sales Agent",
            mission="Remember what each customer cares about across sales calls.",
        )
    except Exception:
        # Already exists (created in the dashboard) — that's fine.
        pass
    _bank_ready = True


def save_memory(customer: str, notes: str) -> None:
    """Store ``notes`` about ``customer`` in the shared bank, tagged to them."""
    _ensure_bank()
    _call(
        _client.retain,
        bank_id=BANK_ID,
        content=notes,
        context=f"Sales call notes for {customer}",
        tags=[_customer_tag(customer)],
    )


def recall_memory(customer: str) -> str:
    """Return everything Hindsight knows about ``customer`` as one text block.

    Only memories tagged with this customer are returned (``all_strict`` also
    excludes any untagged memory), so customers never bleed into each other.
    """
    _ensure_bank()
    resp = _call(
        _client.recall,
        bank_id=BANK_ID,
        query=(
            f"Everything known about {customer}: their priorities, blockers, "
            "concerns, budget, timeline, and any context from prior calls."
        ),
        tags=[_customer_tag(customer)],
        tags_match="all_strict",
        budget="high",
    )
    lines = [r.text for r in resp.results if getattr(r, "text", None)]
    return "\n".join(f"- {line}" for line in lines)


if __name__ == "__main__":
    # Self-test: simulate two calls with one customer, then recall.
    # Also store a second customer to prove memories stay isolated.
    print("=== Hindsight memory self-test ===\n")

    print("Saving call 1 notes for Acme Corp...")
    save_memory(
        "Acme Corp",
        "Acme is evaluating us vs a competitor. Main concern is data security "
        "and SOC 2 compliance. Decision maker is Priya, the CTO. Budget ~$50k/yr.",
    )

    print("Saving call 2 notes for Acme Corp...")
    save_memory(
        "Acme Corp",
        "On call 2 Priya said the real blocker is a 3-week procurement review. "
        "She wants a security questionnaire filled out before they can proceed.",
    )

    print("Saving notes for a different customer (Globex) to test isolation...")
    save_memory(
        "Globex",
        "Globex only cares about price and a fast onboarding. No security concerns.",
    )

    print("\n--- recall_memory('Acme Corp') ---")
    print(recall_memory("Acme Corp") or "(nothing recalled)")

    print("\n--- recall_memory('Globex') ---")
    print(recall_memory("Globex") or "(nothing recalled)")

    print("\nDone. Acme recall should mention security/SOC 2/procurement and")
    print("NOT mention Globex's price/onboarding (and vice versa).")
