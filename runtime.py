"""
Runtime layer for Sales Follow-up Agent.
Exposes ask_ai(prompt) that uses cascadeflow with Groq free tier models.
"""

import os
import asyncio
import time
import json
import atexit
from datetime import datetime
from dotenv import load_dotenv
from cascadeflow import CascadeAgent, ModelConfig

# Load environment variables
load_dotenv()

# Get API key from environment
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in environment variables")

# Define models (both free Groq models)
drafter = ModelConfig(
    name="qwen/qwen3-32b",
    provider="groq",
    cost=0.0,
    api_key=GROQ_API_KEY,
    max_tokens=2048,
    quality_score=0.7
)

verifier = ModelConfig(
    name="openai/gpt-oss-120b",
    provider="groq",
    cost=0.0,
    api_key=GROQ_API_KEY,
    max_tokens=2048,
    quality_score=0.9
)

# FIX 1: Create agent with higher quality threshold so complex prompts escalate
agent = CascadeAgent(
    models=[drafter, verifier], 
    enable_cascade=True,
    quality={"threshold": 0.72}
)

# In-memory decision log
_decisions = []

# Path to decision log file
DECISIONS_FILE = os.path.join(os.path.dirname(__file__), "decisions.json")

# BUG FIX 1: Create ONE persistent event loop for the entire module
# This prevents "Event loop is closed" errors when calling ask_ai multiple times
_loop = asyncio.new_event_loop()
asyncio.set_event_loop(_loop)

# Close the loop on program exit
def _cleanup_loop():
    if _loop and not _loop.is_closed():
        _loop.close()

atexit.register(_cleanup_loop)


async def _ask_ai_async(prompt: str, retries: int = 2, force_escalate: bool = False) -> str:
    """
    Internal async function that calls the cascade agent with retry logic.
    
    Args:
        prompt: The user prompt
        retries: Number of retry attempts on error
        force_escalate: If True, force use of the bigger verifier model
    """
    for attempt in range(retries + 1):
        try:
            if force_escalate:
                # FIX 2: Force escalation by running agent with only the verifier model
                # Create a temporary single-model agent using only the verifier
                from cascadeflow import CascadeAgent
                forced_agent = CascadeAgent(models=[verifier], enable_cascade=False)
                
                import time as time_module
                start = time_module.time()
                result = await forced_agent.run(prompt, max_tokens=2048)
                elapsed_ms = (time_module.time() - start) * 1000
                
                # Modify result to show it was forced escalation
                class ForcedResult:
                    def __init__(self, original_result, elapsed):
                        self.content = original_result.content
                        self.model_used = verifier.name
                        self.cascaded = True
                        self.draft_accepted = False
                        self.reason = "forced escalation (demo)"
                        self.latency_ms = elapsed
                        self.quality_score = None
                        self.quality_threshold = None
                        self.draft_model = drafter.name
                        self.verifier_model = verifier.name
                        self.cost_saved = None
                        self.metadata = original_result.metadata if hasattr(original_result, 'metadata') else {}
                
                forced_result = ForcedResult(result, elapsed_ms)
                _log_decision(prompt, forced_result, error=None)
                return forced_result.content
            else:
                # Normal cascade behavior
                result = await agent.run(prompt, max_tokens=2048)
                _log_decision(prompt, result, error=None)
                return result.content
                
        except Exception as e:
            if attempt < retries:
                # Exponential backoff: 1s, then 2s
                wait_time = 2 ** attempt
                time.sleep(wait_time)
            else:
                # All retries failed - log error
                _log_decision(prompt, None, error=str(e))
                return f"[ask_ai error: {str(e)}]"


def ask_ai(prompt: str, force_escalate: bool = False) -> str:
    """
    Main sync function for AI calls.
    Tries cheap model first, escalates to bigger model if quality gate fails.
    
    Args:
        prompt: The user prompt/question
        force_escalate: If True, force use of the bigger verifier model (optional, default False)
        
    Returns:
        AI response as plain string
    """
    try:
        # BUG FIX 1: Use persistent event loop instead of asyncio.run()
        # This prevents "Event loop is closed" on subsequent calls
        return _loop.run_until_complete(_ask_ai_async(prompt, force_escalate=force_escalate))
    except Exception as e:
        # Log error and return fallback
        _log_decision(prompt, None, error=str(e))
        return f"[ask_ai error: {str(e)}]"


def _log_decision(prompt: str, result, error: str = None):
    """
    Log a decision entry to in-memory list and save to file.
    
    Args:
        prompt: The user prompt
        result: CascadeResult object (or None if error)
        error: Error message if call failed
    """
    # Truncate prompt to ~200 chars for readability
    truncated_prompt = prompt[:200] + "..." if len(prompt) > 200 else prompt
    
    if error:
        # Minimal error entry
        entry = {
            "timestamp": datetime.now().isoformat(),
            "prompt": truncated_prompt,
            "error": error,
            "model_used": None,
            "escalated": None,
            "draft_accepted": None,
            "reason": None,
            "latency_seconds": None,
            "quality_score": None,
            "quality_threshold": None,
            "draft_model": None,
            "verifier_model": None,
            "cost_saved": None,
            "tokens": None
        }
    else:
        # BUG FIX 3: Calculate token totals correctly
        tokens = None
        if result.metadata:
            pt = result.metadata.get("prompt_tokens", 0) or 0
            ct = result.metadata.get("completion_tokens", 0) or 0
            if pt > 0 or ct > 0:
                tokens = {
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": pt + ct
                }
        
        # BUG FIX 2: "escalated" means verifier was actually used (draft NOT accepted)
        escalated = not bool(result.draft_accepted)
        
        # Full entry with CascadeResult data
        entry = {
            "timestamp": datetime.now().isoformat(),
            "prompt": truncated_prompt,
            "model_used": result.model_used,
            "escalated": escalated,
            "draft_accepted": bool(result.draft_accepted),
            "reason": result.reason,
            "latency_seconds": round((result.latency_ms or 0) / 1000, 3),
            "quality_score": result.quality_score,
            "quality_threshold": result.quality_threshold,
            "draft_model": result.draft_model,
            "verifier_model": result.verifier_model,
            "cost_saved": result.cost_saved,
            "tokens": tokens
        }
    
    # Append to in-memory list
    _decisions.append(entry)
    
    # Write to file (with error handling so file issues don't crash ask_ai)
    try:
        with open(DECISIONS_FILE, "w", encoding="utf-8") as f:
            json.dump(_decisions, f, indent=2, ensure_ascii=False)
    except Exception as write_error:
        # Log to stderr but don't crash
        print(f"Warning: Could not write decisions.json: {write_error}", flush=True)


def get_decisions() -> list:
    """
    Returns the full list of all decisions logged so far.
    
    Returns:
        List of decision dictionaries
    """
    return _decisions



if __name__ == "__main__":
    """
    Demo block: test prompts from easy to hard to show cascade behavior.
    """
    # Test prompts ordered from easy to hard
    test_prompts = [
        "What is 2+2?",
        "Name a primary color.",
        "Write a two-line haiku about the sea.",
        "Explain quantum entanglement, then give a real-world analogy, then list 3 current applications with one sentence each.",
        "Compare the causes of World War 1 and World War 2 in a structured way, and explain how they differ."
    ]
    
    print("=" * 80)
    print("RUNTIME.PY DEMO - Testing cascadeflow with Groq free tier")
    print("=" * 80)
    
    # Run each prompt with normal cascade logic
    for i, prompt in enumerate(test_prompts, 1):
        print(f"\n{'─' * 80}")
        print(f"PROMPT {i}: {prompt}")
        print(f"{'─' * 80}")
        
        reply = ask_ai(prompt)
        
        # Truncate long replies for readability
        if len(reply) > 300:
            print(f"REPLY: {reply[:300]}...")
        else:
            print(f"REPLY: {reply}")
    
    # Add one forced escalation call to guarantee we show escalation
    print(f"\n{'─' * 80}")
    print(f"PROMPT 6 (FORCED ESCALATION): Draft a detailed sales follow-up email summarizing a 30-minute call.")
    print(f"{'─' * 80}")
    
    reply = ask_ai("Draft a detailed sales follow-up email summarizing a 30-minute call.", force_escalate=True)
    
    if len(reply) > 300:
        print(f"REPLY: {reply[:300]}...")
    else:
        print(f"REPLY: {reply}")
    
    # Print decision log
    print(f"\n{'=' * 80}")
    print("DECISION LOG")
    print("=" * 80)
    print(json.dumps(get_decisions(), indent=2))
    
    # Compute and print summary
    print(f"\n{'=' * 80}")
    print("SUMMARY")
    print("=" * 80)
    
    decisions = get_decisions()
    total_calls = len(decisions)
    cheap_only = sum(1 for d in decisions if d.get("escalated") == False)
    escalated = sum(1 for d in decisions if d.get("escalated") == True)
    total_tokens = sum(d.get("tokens", {}).get("total_tokens", 0) if d.get("tokens") else 0 for d in decisions)
    total_latency = sum(d.get("latency_seconds", 0) or 0 for d in decisions)
    
    print(f"SUMMARY: {total_calls} calls | {cheap_only} cheap-only | {escalated} escalated | {total_tokens} total tokens | {total_latency:.1f}s total latency")
    print("=" * 80)
