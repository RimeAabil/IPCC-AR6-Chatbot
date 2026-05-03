import os
import time
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="IPCC Chatbot",
    page_icon="🌍",
    layout="centered",
)

st.title("🌍 IPCC AR6 Chatbot")
st.caption("Ask questions about climate science (IPCC reports)")

# ── Session state ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Display chat history ───────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Input box ─────────────────────────────────────────────────
question = st.chat_input("Ask something about climate change...")

if question:
    # show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # call backend
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            t0 = time.time()
            try:
                resp = requests.post(
                    f"{API_URL}/ask",
                    json={"question": question, "k": 4},
                    timeout=120,
                )

                elapsed = time.time() - t0

                if resp.ok:
                    data = resp.json()
                    answer = data.get("answer", "No answer found.")

                    st.markdown(answer)

                    # optional sources (simple)
                    sources = data.get("sources", [])
                    if sources:
                        with st.expander("Sources"):
                            for s in sources:
                                st.markdown(
                                    f"- **{s.get('source_file', 'Unknown')}**: {s.get('snippet', '')[:200]}..."
                                )

                    st.caption(f"⏱️ {elapsed:.1f}s | 🧠 {data.get('model','unknown')}")

                else:
                    error_msg = f"API Error {resp.status_code}"
                    st.error(error_msg)
                    answer = error_msg

            except Exception as e:
                answer = f"Error: {e}"
                st.error(answer)

    # save assistant message
    st.session_state.messages.append({"role": "assistant", "content": answer})