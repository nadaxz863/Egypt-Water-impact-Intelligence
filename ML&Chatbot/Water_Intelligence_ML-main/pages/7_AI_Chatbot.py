import json
import streamlit as st
from src.visualization.ui import setup_page, warn
from src.chatbot import gemini as G
from src.chatbot.tools import TOOLS, call_tool

setup_page("AI Chatbot", "Gemini assistant that answers only from the project data and validated models")
warn("Answers are labelled HISTORICAL ACTUAL, MODEL PREDICTION or HYPOTHETICAL SCENARIO. The assistant calls approved data/model functions and cannot run code.")
key = G.get_api_key()
if not key:
    st.info("Gemini is not configured. Add `GEMINI_API_KEY` to `.streamlit/secrets.toml` (local) or Secrets (Streamlit Cloud). "
            "The rest of the app works without it, and you can use the direct tools below.")
model = G.get_model_name()
st.caption(f"Model: `{model}` (change with GEMINI_MODEL)")

with st.expander("Model check"):
    st.write("Ask Google which models this API key can use for chat, and see whether the configured model is one of them.")
    if st.button("Check model", disabled=not key):
        with st.spinner("Asking Google for the model list..."):
            st.session_state["gemini_model_status"] = G.model_status()
    status = st.session_state.get("gemini_model_status")
    if status and status.get("model") == model:
        if status.get("error"):
            st.error(status["error"])
        elif status.get("available"):
            st.success(f"`{model}` is available for this key.")
        else:
            st.error(f"`{model}` is not in the list this key can use. Set `GEMINI_MODEL` to one of the models below.")
        if status.get("models"):
            st.caption("Models that support chat (generateContent):")
            st.code("\n".join(status["models"]), language="text")
    elif status:
        st.info("The model name changed since the last check; run the check again.")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
for role, text in st.session_state.chat_history:
    with st.chat_message(role):
        st.markdown(text)
examples = ["What was Egypt's agricultural water withdrawal in 2020?", "What is the expected wheat yield?",
            "What happens to predicted wheat yield if water availability decreases by 10%?",
            "What are the most important features in the crop yield model?",
            "What is the historical trend in hydroelectric generation?"]
with st.expander("Example questions"):
    for e in examples:
        st.write("• " + e)
q = st.chat_input("Ask about water, crops, electricity, climate or the models", disabled=not key)
if q and key:
    st.session_state.chat_history.append(("user", q))
    with st.chat_message("user"):
        st.markdown(q)
    # Rebuild the chat if GEMINI_MODEL changed, so a new model name is actually used.
    if st.session_state.get("gemini_model") not in (None, model):
        st.session_state.pop("gemini_session", None)
    with st.chat_message("assistant"):
        try:
            if "gemini_session" not in st.session_state:
                st.session_state.gemini_session = G.ChatSession()
                st.session_state.gemini_model = model
            with st.spinner("Thinking..."):
                ans = st.session_state.gemini_session.ask(q)
            st.markdown(ans)
            st.session_state.chat_history.append(("assistant", ans))
        except G.ChatbotUnavailable as e:
            # Show the real reason (finish reason, safety block, tool loop, API error) instead of a blank reply.
            st.error(str(e))
            st.session_state.chat_history.append(("assistant", f"⚠️ {e}"))
        except Exception as e:  # anything unexpected must still be visible, never a silent empty answer
            st.error(f"Unexpected chatbot error: {e}")
            st.session_state.chat_history.append(("assistant", f"⚠️ Unexpected chatbot error: {e}"))
if st.button("Clear conversation"):
    st.session_state.chat_history = []
    st.session_state.pop("gemini_session", None)
    st.session_state.pop("gemini_model", None)
    st.rerun()

with st.expander("Direct tools (no Gemini needed)"):
    name = st.selectbox("Tool", list(TOOLS))
    st.caption((TOOLS[name].__doc__ or "").strip())
    args = st.text_area("Arguments (JSON)", value='{"indicator": "Agricultural water withdrawal", "year": 2020}' if name == "get_indicator_value" else "{}")
    if st.button("Run tool"):
        try:
            st.json(call_tool(name, **json.loads(args)))
        except Exception as e:
            st.error(f"Invalid arguments: {e}")
