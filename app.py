"""Multi-LLM chatbot: one chat UI for OpenAI, Claude, Gemini, Groq and local Ollama models.

Run with:  streamlit run app.py
"""
import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from providers import PROVIDERS, friendly_error, ollama_is_running, resolve_api_key

load_dotenv()

MAX_HISTORY_MESSAGES = 10  # last 5 question/answer pairs sent as context; keeps cost and latency down

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful AI assistant. Use the earlier messages in this conversation as context "
     "whenever the user refers to them, without asking them to repeat themselves. "
     "If you don't know something, say so instead of guessing."),
    MessagesPlaceholder("chat_history"),
    ("human", "{question}"),
])

st.set_page_config(page_title="Multi-LLM Chatbot", page_icon="🤖")
st.title("🤖 Multi-LLM Chatbot")
st.caption("Chat with OpenAI, Claude, Gemini, Groq or a local Ollama model, and switch models mid-conversation to compare answers.")

@st.cache_data(ttl=30, show_spinner=False)
def detect_ollama() -> bool:
    """Checked at most every 30 seconds, so starting Ollama later is picked up after a refresh."""
    return ollama_is_running()


# Local Ollama models are offered only when Ollama is running on this machine,
# so a cloud deployment shows the cloud providers only.
available_providers = {name: p for name, p in PROVIDERS.items() if not p.local or detect_ollama()}

# Each message is stored with the model that wrote it, so answers can be compared.
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role": "user" | "assistant", "content": str, "model": str | None}]

with st.sidebar:
    st.header("Model settings")
    provider_name = st.selectbox("Provider", list(available_providers))
    provider = available_providers[provider_name]
    if len(available_providers) < len(PROVIDERS):
        st.caption("Local Ollama models appear here when Ollama is running on this machine.")

    model = st.selectbox("Model", provider.models, key=f"model_{provider_name}")
    custom_model = st.text_input("Or type another model name", key=f"custom_{provider_name}",
                                 help="Use this for any model not in the list.")
    model = custom_model.strip() or model

    api_key = None
    if provider.needs_key:
        typed_key = st.text_input(f"{provider_name} API key", type="password", key=f"key_{provider_name}",
                                  help=f"Leave empty to use {' or '.join(provider.env_keys)} from your .env file.")
        api_key = resolve_api_key(provider, typed_key)
        if api_key and not typed_key:
            st.caption("Using the key from your .env file.")
    else:
        st.caption("Runs locally with Ollama. No API key needed and your data stays on this machine.")

    temperature = st.slider("Temperature", 0.0, provider.max_temperature, min(0.7, provider.max_temperature), 0.1,
                            key=f"temp_{provider_name}", help="Lower is more focused, higher is more creative.")
    max_tokens = st.slider("Max tokens", 256, 4096, 1024, 128,
                           help="Upper limit on answer length. Reasoning models also spend tokens thinking, so keep this generous.")

    if st.button("Clear chat"):
        st.session_state.messages = []

# Show the conversation so far first, so new messages always appear at the bottom, once.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("model"):
            st.caption(message["model"])

question = st.chat_input("Ask anything")

if question:
    if provider.needs_key and not api_key:
        st.warning(f"Enter your {provider_name} API key in the sidebar, or add {provider.env_keys[0]} to your .env file.")
        st.stop()

    with st.chat_message("user"):
        st.markdown(question)

    history = [
        HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
        for m in st.session_state.messages[-MAX_HISTORY_MESSAGES:]
    ]
    model_label = f"{provider_name} · {model}"

    with st.chat_message("assistant"):
        try:
            llm = provider.build(model=model, temperature=temperature, max_tokens=max_tokens, api_key=api_key)
            chain = PROMPT | llm | StrOutputParser()
            # Stream the answer word by word as it is generated.
            answer = st.write_stream(chain.stream({"question": question, "chat_history": history}))
        except Exception as exc:
            st.error(friendly_error(provider, model, exc))
            st.stop()

        if not answer:
            answer = "(The model returned an empty answer. Try raising Max tokens.)"
            st.warning(answer)
        st.caption(model_label)

    st.session_state.messages.extend([
        {"role": "user", "content": question, "model": None},
        {"role": "assistant", "content": answer, "model": model_label},
    ])
