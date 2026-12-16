# Multi-LLM Chatbot

One Streamlit chat app for five LLM providers: **OpenAI, Anthropic Claude, Google Gemini, Groq and local open-source models through Ollama**. You can switch provider or model mid-conversation and the chat history carries over, so you can compare how different models answer the same questions. Each answer is labelled with the model that wrote it.

## Features

- **5 providers behind one interface:** cloud APIs and fully local models
- **Streaming answers:** text appears word by word as it's generated
- **Conversation memory:** the last 10 messages are sent as context, which keeps follow-ups working without unbounded token cost
- **Model comparison:** every answer is tagged with its provider and model
- **Configurable:** temperature, max tokens, and any model name (not only the listed ones)
- **Flexible keys:** type a key in the sidebar or keep it in `.env`
- **Friendly errors:** clear messages for a missing or invalid key, an unknown model, rate limits, or Ollama not running, instead of stack traces

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit chat UI<br/>app.py]
    UI --> P[Prompt template<br/>system + last 10 messages + question]
    P --> F{Provider registry<br/>providers.py}
    F --> O[OpenAI]
    F --> C[Anthropic Claude]
    F --> G[Google Gemini]
    F --> Q[Groq]
    F --> L[Ollama<br/>local models]
    O & C & G & Q & L --> S[StrOutputParser<br/>streamed tokens]
    S --> UI
```

`providers.py` describes each provider once: its model list, its API-key environment variables, its temperature limit, and a function that builds the LangChain chat model. The app builds one LCEL chain (`prompt | llm | parser`) and streams it. It never needs to know which provider it is talking to. Adding a sixth provider means adding one entry to the registry.

## OpenAI vs open-source models (what I found)

| | Cloud APIs (OpenAI, Claude, Gemini) | Open-source models via Ollama |
|---|---|---|
| **Answer quality** | Higher, especially on complex tasks | Good for simple tasks; depends on model size |
| **Latency** | Fast; runs on the provider's infrastructure | Depends on your own hardware (CPU or GPU) |
| **Cost** | Pay per token, so cost grows with usage | No API cost, but needs capable hardware |
| **Privacy** | Prompts are sent to the provider's servers | Data never leaves your machine |
| **Operations** | Fully managed and scales on demand | You install, update and scale it yourself |

**When to use which:** cloud models suit complex reasoning and production apps that need the best quality. Open-source models suit private data, offline use, or cutting API costs when you already have the compute. Groq sits in between: open models served on fast cloud hardware.

## Tech stack

Python · Streamlit · LangChain (LCEL, `ChatPromptTemplate`, `MessagesPlaceholder`) · langchain-openai · langchain-anthropic · langchain-google-genai · langchain-groq · langchain-ollama

## Setup

```bash
git clone https://github.com/bhaskar0125/multi-llm-chatbot.git
cd multi-llm-chatbot
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # add keys only for the providers you want to use
streamlit run app.py
```

**Local models:** install [Ollama](https://ollama.com), then pull a model, for example `ollama pull gemma3:1b`. Select "Ollama (local)" in the sidebar. No API key is needed.

## Project structure

```text
multi-llm-chatbot/
├── app.py            # Streamlit UI, chat memory, streaming
├── providers.py      # Provider registry: models, keys, builders, error messages
├── requirements.txt
├── .env.example      # Template for your API keys
└── .gitignore
```

## Future improvements

- Side-by-side mode that sends one question to two models at once
- Show token usage and estimated cost per answer
- Save and reload conversations
- Add RAG over uploaded documents (see my [RAG PDF chatbot](https://github.com/bhaskar0125/RAG-PDF-chatbot-Streamlit-FastAPI))
