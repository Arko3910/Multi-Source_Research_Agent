# Multi-Source Research Agent

An LLM research agent that turns a topic into a structured, cited report and then answers follow-up questions about it.

**Live demo:** [huggingface.co/spaces/Arko3910/Multi-Source_Research_Agent](https://huggingface.co/spaces/Arko3910/Multi-Source_Research_Agent)

## How it works

```
topic ──► query planner (LLM) ──► 4 targeted web searches (Serper)
                                         │
                                         ▼
                          de-duplicate results (≤16 sources)
                                         │
                                         ▼
                 report synthesis (LLM, numbered [Source N] citations)
                                         │
                                         ▼
          report chunked + embedded into FAISS ──► follow-up Q&A (RetrievalQA)
```

1. **Plan:** Llama 3.3 70B generates four search queries covering current state, challenges, recent developments and outlook.
2. **Search:** each query runs through the Serper Google Search API; results are merged and de-duplicated by URL.
3. **Synthesize:** the model writes a report with fixed sections (Executive Summary, Key Findings, Current State, Challenges, Trends, Conclusion) and cites sources by number. The system prompt forbids content not present in the sources.
4. **Follow-up:** the report is split on section headings, embedded with `all-MiniLM-L6-v2` and indexed in FAISS. Follow-up questions are answered by Llama 3.1 8B using only the retrieved report context.

## Tech stack

| Component | Choice |
|---|---|
| Orchestration | LangChain |
| Planning and synthesis | Llama 3.3 70B via Groq |
| Follow-up Q&A | Llama 3.1 8B via Groq, LangChain `RetrievalQA` |
| Web search | Serper API |
| Embeddings / vector store | Sentence-Transformers `all-MiniLM-L6-v2`, FAISS |
| Interface | Gradio |

## Run locally

```bash
git clone https://github.com/Arko3910/Multi-Source_Research_Agent.git
cd Multi-Source_Research_Agent
pip install -r requirements.txt
export GROQ_API_KEY=...      # https://console.groq.com
export SERPER_API_KEY=...    # https://serper.dev
python app.py
```

## Project structure

| File | Purpose |
|---|---|
| `agent.py` | Query planning, web search, report synthesis |
| `qa.py` | Report vector store and follow-up question answering |
| `app.py` | Gradio interface and session state |

## Limitations

- Search uses result snippets, not full page content.
- Session state is held in memory per running instance.

## License

MIT · Built by [Asifuzzaman Arko](https://github.com/Arko3910)
