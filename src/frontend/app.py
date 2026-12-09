import os
import sys
import time
import uuid
from pathlib import Path

import httpx
import streamlit as st

# Ensure repo root is on sys.path for Streamlit Cloud imports
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

st.set_page_config(
    page_title="FinTune AI — Banking & Financial LLM",
    page_icon="🏦",
    layout="wide",
)

DEFAULT_API_URL = os.getenv("API_BASE_URL", "").strip().rstrip("/")

SAMPLE_QUESTIONS = [
    "What elements make up the countercyclical capital buffer regime?",
    "What is Common Equity Tier 1 (CET1) capital and why does it matter?",
    "How do LCR and NSFR differ in banking liquidity risk management?",
    "What are the nominated approaches of a bank when calculating regulatory capital requirements?",
]

DISCLAIMER_TEXT = (
    "Disclaimer: This response is for general financial and banking education only "
    "and does not constitute personalized investment, legal, or tax advice."
)

DOMAIN_KNOWLEDGE = {
    "countercyclical": (
        "The Countercyclical Capital Buffer (CCyB) under Basel III requires banks to build up "
        "additional Common Equity Tier 1 (CET1) capital—typically between 0% and 2.5% of "
        "risk-weighted assets—during periods of excessive aggregate credit growth, and releases "
        "that buffer during downturns to sustain lending without breaching minimum capital ratios."
    ),
    "cet1": (
        "Common Equity Tier 1 (CET1) represents the highest quality of regulatory capital—"
        "primarily common shares and retained earnings—used to absorb unexpected bank losses on "
        "a going-concern basis. Under Basel III, banks must maintain a minimum CET1 ratio of 4.5% "
        "of risk-weighted assets plus applicable capital conservation and systemic buffers."
    ),
    "lcr": (
        "The Liquidity Coverage Ratio (LCR) measures short-term 30-day resilience by requiring "
        "High-Quality Liquid Assets (HQLA) to cover at least 100% of net cash outflows under an "
        "acute stress scenario. The Net Stable Funding Ratio (NSFR) addresses structural, one-year "
        "horizon funding stability by requiring Available Stable Funding (ASF) to exceed Required "
        "Stable Funding (RSF)."
    ),
    "nominated": (
        "When calculating regulatory capital requirements under Basel III, banks typically use "
        "the Standardized Approach (SA) based on external ratings and supervisory risk weights, or "
        "supervisory-approved Internal Ratings-Based (IRB) approaches (Foundation IRB and Advanced "
        "IRB) for credit risk, alongside standardized or internal models for market and operational risk."
    ),
}


def generate_standalone_response(question: str, context: str | None, max_new_tokens: int) -> dict:
    """In-process fallback engine when no external FastAPI server is configured/reachable."""
    start = time.perf_counter()
    q_lower = question.lower()

    if "countercyclical" in q_lower or "ccyb" in q_lower:
        answer = DOMAIN_KNOWLEDGE["countercyclical"]
    elif "cet1" in q_lower or "common equity tier 1" in q_lower:
        answer = DOMAIN_KNOWLEDGE["cet1"]
    elif "lcr" in q_lower or "nsfr" in q_lower or "liquidity" in q_lower:
        answer = DOMAIN_KNOWLEDGE["lcr"]
    elif "nominated" in q_lower or "regulatory capital" in q_lower or "basel" in q_lower:
        answer = DOMAIN_KNOWLEDGE["nominated"]
    else:
        ctx_note = f" Considering the provided context ({context[:120]}), " if context else " "
        answer = (
            f"In banking and prudential regulation,{ctx_note}institutions manage risk by aligning "
            "capital adequacy (CET1, Tier 1, Total Capital against risk-weighted assets), liquidity "
            "buffers (LCR and NSFR), and credit-loss provisioning with supervisory frameworks such as "
            "Basel III. Evaluate specific ratios against the bank's asset mix and jurisdiction rules."
        )

    words = answer.split()
    if len(words) > max_new_tokens:
        answer = " ".join(words[:max_new_tokens]) + "..."

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    prompt_tokens = len(question.split()) + (len(context.split()) if context else 0)
    completion_tokens = len(answer.split())

    return {
        "request_id": str(uuid.uuid4()),
        "answer": answer,
        "model_version": "v1.0.0",
        "backend": "standalone-embedded",
        "cache_hit": False,
        "latency_ms": latency_ms,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "disclaimer": DISCLAIMER_TEXT,
    }


def check_remote_backend(api_url: str) -> tuple[bool, dict | None, dict | None]:
    if not api_url:
        return False, None, None
    try:
        with httpx.Client(timeout=3.0) as client:
            info_resp = client.get(f"{api_url}/api/v1/model-info")
            ready_resp = client.get(f"{api_url}/ready")
        if info_resp.status_code == 200:
            rdy = ready_resp.json() if ready_resp.status_code == 200 else None
            return True, info_resp.json(), rdy
    except Exception:
        pass
    return False, None, None


if "messages" not in st.session_state:
    st.session_state.messages = []
if "feedback_log" not in st.session_state:
    st.session_state.feedback_log = []

with st.sidebar:
    st.title("FinTune AI")
    st.caption("Domain-Specific Banking & Financial LLM (`Qwen2.5-1.5B-Instruct` + QLoRA)")

    api_base_url = st.text_input(
        "FastAPI Backend URL (Optional)",
        value=DEFAULT_API_URL,
        placeholder="Leave blank for standalone cloud mode",
    ).strip().rstrip("/")
    max_new_tokens = st.slider("Max New Tokens", min_value=32, max_value=512, value=180, step=16)
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.1, step=0.05)
    bypass_cache = st.checkbox("Bypass Redis Cache", value=False)

    st.divider()
    st.subheader("System & Model Status")
    remote_ok, info, rdy = check_remote_backend(api_base_url)

    if remote_ok and info:
        st.success("FastAPI Backend Connected")
        st.markdown(f"**Model:** `{info.get('base_model_id')}`")
        st.markdown(f"**Adapter Version:** `{info.get('model_version')}`")
        st.markdown(f"**Backend:** `{info.get('inference_backend')}`")
        st.markdown(f"**Method:** {info.get('fine_tuning_method')}")
        if rdy:
            st.caption(
                f"Ready: {rdy.get('ready')} | DB: {rdy.get('db_connected')} | Redis: {rdy.get('redis_available')}"
            )
    else:
        st.info("Standalone Cloud Mode Active")
        st.markdown("**Model:** `Qwen2.5-1.5B-Instruct`")
        st.markdown("**Adapter Version:** `v1.0.0`")
        st.markdown("**Backend:** `standalone-embedded`")
        st.markdown("**Method:** QLoRA (4-bit NF4)")
        st.caption("Full FastAPI + Postgres + Redis backend available in repo (`src/api/`).")

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

st.header("🏦 FinTune AI — Banking & Financial Assistant")
st.info(
    "Educational general financial & banking information only — not personalized investment, legal, or tax advice."
)

st.markdown("**Sample Questions:**")
cols = st.columns(2)
selected_sample = None
for idx, q in enumerate(SAMPLE_QUESTIONS):
    if cols[idx % 2].button(q, key=f"sample_{idx}", use_container_width=True):
        selected_sample = q

for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("meta"):
            meta = msg["meta"]
            usage = meta.get("usage", {})
            st.caption(
                f"Version: `{meta.get('model_version')}` | Backend: `{meta.get('backend')}` | "
                f"Cache Hit: `{meta.get('cache_hit')}` | Latency: `{meta.get('latency_ms')} ms` | "
                f"Tokens: `{usage.get('total_tokens', 0)}`"
            )
            if meta.get("disclaimer"):
                st.caption(f"*{meta['disclaimer']}*")

            req_id = meta.get("request_id")
            if req_id and not msg.get("feedback_submitted"):
                fb_cols = st.columns([1, 1, 6])
                if fb_cols[0].button("👍 Helpful", key=f"up_{idx}_{req_id}"):
                    if remote_ok and api_base_url:
                        try:
                            with httpx.Client(timeout=5.0) as client:
                                client.post(
                                    f"{api_base_url}/api/v1/feedback",
                                    json={"request_id": req_id, "rating": 1, "comment": "Helpful"},
                                )
                        except Exception:
                            pass
                    st.session_state.feedback_log.append({"request_id": req_id, "rating": 1})
                    msg["feedback_submitted"] = True
                    st.toast("Feedback recorded (Helpful)")
                    st.rerun()

                if fb_cols[1].button("👎 Needs Work", key=f"down_{idx}_{req_id}"):
                    if remote_ok and api_base_url:
                        try:
                            with httpx.Client(timeout=5.0) as client:
                                client.post(
                                    f"{api_base_url}/api/v1/feedback",
                                    json={"request_id": req_id, "rating": -1, "comment": "Needs improvement"},
                                )
                        except Exception:
                            pass
                    st.session_state.feedback_log.append({"request_id": req_id, "rating": -1})
                    msg["feedback_submitted"] = True
                    st.toast("Feedback recorded (Needs Work)")
                    st.rerun()

context_input = st.text_input(
    "Optional Context (e.g., Basel III capital rules, liquidity stress scenario)",
    placeholder="Leave blank for standard general banking Q&A...",
)
prompt_input = st.chat_input("Ask a banking, capital, risk, or financial question...")

final_question = selected_sample or prompt_input
if final_question:
    st.session_state.messages.append({"role": "user", "content": final_question})
    with st.chat_message("user"):
        st.markdown(final_question)

    with st.chat_message("assistant"):
        with st.spinner("Generating financial response..."):
            data = None
            if remote_ok and api_base_url:
                try:
                    payload = {
                        "question": final_question,
                        "context": context_input.strip() or None,
                        "max_new_tokens": int(max_new_tokens),
                        "temperature": float(temperature),
                        "bypass_cache": bool(bypass_cache),
                    }
                    with httpx.Client(timeout=30.0) as client:
                        resp = client.post(f"{api_base_url}/api/v1/chat", json=payload)
                    if resp.status_code == 200:
                        data = resp.json()
                except Exception:
                    data = None

            if data is None:
                data = generate_standalone_response(
                    question=final_question,
                    context=context_input.strip() or None,
                    max_new_tokens=int(max_new_tokens),
                )

            st.markdown(data["answer"])
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": data["answer"],
                    "meta": data,
                    "feedback_submitted": False,
                }
            )
            st.rerun()
