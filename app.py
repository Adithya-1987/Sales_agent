"""Streamlit demo for the Sales Follow-up Agent.

Pick a call (1-5), process it, and watch three things:
  1. the generated follow-up email,
  2. the customer memory growing call over call,
  3. the model-routing / cost decisions behind each AI call.

All state lives in st.session_state (no localStorage / sessionStorage).
"""

import os

import streamlit as st

from agents import process_call
from memory import recall_memory
from runtime import get_decisions

# Always use the IDENTICAL customer-name string everywhere -- memory is tagged
# by this exact string, so any variation would split the customer's memory.
CUSTOMER = "Acme Corp"
DATA_DIR = "data"

st.set_page_config(page_title="Sales Follow-up Agent", page_icon="📧", layout="wide")


# --- session state -----------------------------------------------------------
if "snapshots" not in st.session_state:
    # {call_number: memory_string captured AFTER that call's save}
    st.session_state.snapshots = {}
if "last_email" not in st.session_state:
    st.session_state.last_email = None
if "last_analysis" not in st.session_state:
    st.session_state.last_analysis = None
if "last_call" not in st.session_state:
    st.session_state.last_call = None


def _read_transcript(call_number: int) -> str:
    path = os.path.join(DATA_DIR, f"call{call_number}.txt")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# --- controls ----------------------------------------------------------------
st.title("📧 Sales Follow-up Agent")
st.caption(f"Customer: **{CUSTOMER}** · memory + smart model routing")

col_select, col_btn = st.columns([3, 1])
with col_select:
    call_number = st.selectbox(
        "Select a call to process",
        options=[1, 2, 3, 4, 5],
        format_func=lambda n: f"Call {n}",
    )
with col_btn:
    st.write("")  # vertical spacer to line the button up with the selectbox
    st.write("")
    process_clicked = st.button("Process This Call", type="primary", use_container_width=True)

transcript = _read_transcript(call_number)
with st.expander(f"View transcript — Call {call_number}"):
    st.text(transcript)


# --- process -----------------------------------------------------------------
if process_clicked:
    with st.spinner(f"Processing Call {call_number}… (recall → analyze → write → save)"):
        result = process_call(CUSTOMER, transcript)
        # Snapshot memory AFTER process_call has saved this call's facts, so the
        # snapshot reflects everything known through Call N (grows each call).
        snapshot = recall_memory(CUSTOMER)

    st.session_state.last_email = result["email"]
    st.session_state.last_analysis = result["analysis"]
    st.session_state.last_call = call_number
    st.session_state.snapshots[call_number] = snapshot

st.divider()

# --- Section 1: email --------------------------------------------------------
st.header("1 · Generated Follow-up Email")
if st.session_state.last_email:
    email = st.session_state.last_email
    st.caption(f"For Call {st.session_state.last_call} · {len(email.split())} words")
    st.markdown(email)
    with st.expander("Analyst notes (the real blocker behind this email)"):
        st.markdown(st.session_state.last_analysis or "")
else:
    st.info("Select a call and click **Process This Call** to generate an email.")

st.divider()

# --- Section 2: memory -------------------------------------------------------
st.header("2 · Memory Panel — Customer Context")
st.caption(f"Live recall for {CUSTOMER} (everything Hindsight knows right now):")
current = recall_memory(CUSTOMER)
if current:
    st.markdown(current)
else:
    st.info("Memory is empty. Process Call 1 to start building it.")

if st.session_state.snapshots:
    st.subheader("How memory grew, call by call")
    for n in sorted(st.session_state.snapshots):
        snap = st.session_state.snapshots[n]
        fact_count = len([ln for ln in snap.splitlines() if ln.strip()])
        with st.expander(f"After Call {n} — {fact_count} facts"):
            st.markdown(snap or "_(empty)_")

st.divider()

# --- Section 3: decisions ----------------------------------------------------
st.header("3 · Model Routing — Cost / Decision Panel")
decisions = get_decisions()

if not decisions:
    st.info("No AI calls yet. Process a call to populate the routing log.")
else:
    rows = []
    latencies = []
    escalations = 0
    for d in decisions:
        lat = d.get("latency_seconds")
        esc = d.get("escalated")
        if lat is not None:
            latencies.append(lat)
        if esc:
            escalations += 1
        rows.append({
            "Model": d.get("model_used") or "—",
            "Latency": f"{lat:.2f}s" if lat is not None else "—",
            "Escalated": "Yes" if esc else "No",
            "Reason": d.get("reason") or "—",
        })

    st.dataframe(rows, use_container_width=True, hide_index=True)

    total = len(decisions)
    esc_rate = (escalations / total * 100) if total else 0.0
    avg_lat = (sum(latencies) / len(latencies)) if latencies else 0.0

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Decisions", total)
    m2.metric("Escalation Rate", f"{esc_rate:.0f}%")
    m3.metric("Avg Latency", f"{avg_lat:.2f}s")
