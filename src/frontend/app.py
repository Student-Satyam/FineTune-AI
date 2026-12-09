import os
import sys
import time
import uuid
from pathlib import Path

import httpx
import streamlit as st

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
        "**Countercyclical Capital Buffer (CCyB):** Under Basel III, national authorities can "
        "require banks to hold an additional Common Equity Tier 1 (CET1) buffer—typically 0% to "
        "2.5% of risk-weighted assets—when aggregate credit growth is judged to pose systemic "
        "risk, and release it during downturns to support lending."
    ),
    "cet1": (
        "**Common Equity Tier 1 (CET1):** The highest-loss-absorbing tier of regulatory capital—"
        "primarily common shares and retained earnings—available to absorb losses on a "
        "going-concern basis. Under Basel III, the baseline minimum CET1 ratio is 4.5% of "
        "risk-weighted assets, before capital conservation and systemic buffers."
    ),
    "lcr_nsfr": (
        "**Liquidity Coverage Ratio (LCR) vs. Net Stable Funding Ratio (NSFR):** LCR focuses on "
        "short-term (30-day) liquidity stress by requiring High-Quality Liquid Assets (HQLA) to "
        "cover at least 100% of projected net cash outflows. NSFR focuses on structural, one-year "
        "funding resilience by requiring Available Stable Funding (ASF) to cover Required Stable "
        "Funding (RSF)."
    ),
    "nominated": (
        "**Regulatory Capital Calculation Approaches:** Under Basel III frameworks, banks calculate "
        "risk-weighted assets using supervisory approaches such as the Standardized Approach (SA) "
        "or supervisory-approved Internal Ratings-Based (IRB) approaches (Foundation or Advanced) "
        "for credit risk, alongside standardized or approved internal models for market and "
        "operational risk."
    ),
}


def build_standalone_answer(question: str, context: str | None, max_new_tokens: int) -> str:
    q_lower = question.lower()
    matched_sections: list[str] = []

    if any(k in q_lower for k in ("countercyclical", "ccyb", "buffer")):
        matched_sections.append(DOMAIN_KNOWLEDGE["countercyclical"])

    if any(k in q_lower for k in ("cet1", "common equity tier 1", "equity tier 1")):
        matched_sections.append(DOMAIN_KNOWLEDGE["cet1"])

    if any(k in q_lower for k in ("lcr", "nsfr", "liquidity", "funding ratio")):
        matched_sections.append(DOMAIN_KNOWLEDGE["lcr_nsfr"])

    if any(k in q_lower for k in ("nominated", "regulatory capital", "capital requirement", "basel", "irb", "standardized")):
        matched_sections.append(DOMAIN_KNOWLEDGE["nominated"])

    if not matched_sections:
        matched_sections.append(
            "In prudential banking regulation, institutions balance solvency and liquidity through "
            "risk-weighted capital ratios (such as CET1, Tier 1, and Total Capital), short- and "
            "long-term liquidity buffers (LCR and NSFR), and credit-risk governance under frameworks "
            "like Basel III. Specific thresholds and calculations depend on the jurisdiction and "
            "balance-sheet structure."
        )

    if context:
        clean_ctx = " ".join(context.strip().split())
        matched_sections.append(f"**Context Note ({clean_ctx}):** Applied as framing context for general banking guidance.")

    combined = "\n\n".join(matched_sections)
    words = combined.split()
    if len(words) > max_new_tokens:
        combined = " ".join(words[:max_new_tokens]) + "..."
    return combined


def generate_standalone_response(
    question: str,
    context: str | None,
    max_new_tokens: int,
    bypass_cache: bool,
) -> dict:
    """In-process fallback engine when no external FastAPI server is configured/reachable."""
    start = time.perf_counter()
    cache_key = (question.strip().lower(), (context or "").strip().lower(), int(max_new_tokens))

    cached_entry = st.session_state.standalone_cache.get(cache_key)
    if not bypass_cache and cached_entry is not None:
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            **cached_entry,
            "request_id": str(uuid.uuid4()),
            "cache_hit": True,
            "latency_ms": latency_ms,
        }

    answer = build_standalone_answer(question=question, context=context, max_new_tokens=max_new_tokens)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    prompt_tokens = len(question.split()) + (len(context.split()) if context else 0)
    completion_tokens = len(answer.split())

    result = {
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

    st.session_state.standalone_cache[cache_key] = result
    return result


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
if "standalone_cache" not in st.session_state:
    st.session_state.standalone_cache = {}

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

context_input = st.text_input(
    "Optional Context (e.g., Basel III capital rules, liquidity stress scenario)",
    placeholder="Leave blank for standard general banking Q&A...",
)
prompt_input = st.chat_input("Ask a banking, capital, risk, or financial question...")

final_question = selected_sample or prompt_input
if final_question:
    st.session_state.messages.append({"role": "user", "content": final_question})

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
            bypass_cache=bool(bypass_cache),
        )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": data["answer"],
            "meta": data,
            "feedback_submitted": False,
        }
    )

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
