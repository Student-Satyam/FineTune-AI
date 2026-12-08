import os
import httpx
import streamlit as st

st.set_page_config(
    page_title="FinTune AI — Banking & Financial LLM",
    page_icon="🏦",
    layout="wide",
)

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

SAMPLE_QUESTIONS = [
    "What elements make up the countercyclical capital buffer regime?",
    "What is Common Equity Tier 1 (CET1) capital and why does it matter?",
    "How do LCR and NSFR differ in banking liquidity risk management?",
    "What are the nominated approaches of a bank when calculating regulatory capital requirements?",
]

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.title("FinTune AI")
    st.caption("Domain-Specific Banking & Financial LLM (`Qwen2.5-1.5B-Instruct` + QLoRA)")

    api_base_url = st.text_input("FastAPI Backend URL", value=DEFAULT_API_URL).rstrip("/")
    max_new_tokens = st.slider("Max New Tokens", min_value=32, max_value=512, value=180, step=16)
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.1, step=0.05)
    bypass_cache = st.checkbox("Bypass Redis Cache", value=False)

    st.divider()
    st.subheader("System & Model Status")
    try:
        with httpx.Client(timeout=5.0) as client:
            info_resp = client.get(f"{api_base_url}/api/v1/model-info")
            ready_resp = client.get(f"{api_base_url}/ready")
        if info_resp.status_code == 200:
            info = info_resp.json()
            st.success("API Reachable")
            st.markdown(f"**Model:** `{info.get('base_model_id')}`")
            st.markdown(f"**Adapter Version:** `{info.get('model_version')}`")
            st.markdown(f"**Backend:** `{info.get('inference_backend')}`")
            st.markdown(f"**Method:** {info.get('fine_tuning_method')}")
        else:
            st.warning(f"Model info returned HTTP {info_resp.status_code}")

        if ready_resp.status_code == 200:
            rdy = ready_resp.json()
            st.caption(
                f"Ready: {rdy.get('ready')} | DB: {rdy.get('db_connected')} | Redis: {rdy.get('redis_available')}"
            )
    except Exception as exc:
        st.error(f"Backend offline: {exc}")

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
                    try:
                        with httpx.Client(timeout=5.0) as client:
                            client.post(
                                f"{api_base_url}/api/v1/feedback",
                                json={"request_id": req_id, "rating": 1, "comment": "Helpful"},
                            )
                        msg["feedback_submitted"] = True
                        st.toast("Feedback recorded (Helpful)")
                    except Exception as exc:
                        st.warning(f"Could not send feedback: {exc}")

                if fb_cols[1].button("👎 Needs Work", key=f"down_{idx}_{req_id}"):
                    try:
                        with httpx.Client(timeout=5.0) as client:
                            client.post(
                                f"{api_base_url}/api/v1/feedback",
                                json={"request_id": req_id, "rating": -1, "comment": "Needs improvement"},
                            )
                        msg["feedback_submitted"] = True
                        st.toast("Feedback recorded (Needs Work)")
                    except Exception as exc:
                        st.warning(f"Could not send feedback: {exc}")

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
                else:
                    err_msg = f"API error (HTTP {resp.status_code}): {resp.text}"
                    st.error(err_msg)
                    st.session_state.messages.append({"role": "assistant", "content": err_msg})
            except Exception as exc:
                err_msg = f"Failed to reach FinTune AI API at {api_base_url}: {exc}"
                st.error(err_msg)
                st.session_state.messages.append({"role": "assistant", "content": err_msg})
