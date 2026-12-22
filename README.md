# Agentic RAG with LangGraph

A question-answering agent that decides where to look. It answers from a local PDF when the PDF covers the question, and searches the web when it doesn't. It then checks its answer against the source text before returning it.

Everything runs on a local Ollama model, so no API keys are needed.

## How it works

```mermaid
graph TD
    start([question]) --> retrieve
    retrieve -. PDF covers it .-> generate
    retrieve -. PDF does not cover it .-> web_search
    web_search --> generate
    generate --> check
    check -. unsupported claims, first try .-> generate
    check -. supported, or second try .-> finish([answer])
```

| Step | What it does |
|---|---|
| `retrieve` | Finds the 5 PDF chunks closest to the question in a FAISS index. The model then decides whether they can answer it. |
| `web_search` | Runs two CrewAI agents. One searches the web and picks a page, and the other reads and summarizes it. |
| `generate` | Writes the answer from the PDF chunks or the web summary. |
| `check` | Splits the answer into claims and marks each one as supported or not by the raw source text. |

If a claim is unsupported, the answer is rewritten once from the raw source. If a claim still fails, the answer is returned with a warning that lists it.

## Setup

You need [Ollama](https://ollama.com), [uv](https://docs.astral.sh/uv/) and Python 3.12. CrewAI does not support Python 3.14.

```powershell
ollama pull qwen3.5:9b
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt
curl.exe -L -o genai-principles.pdf https://www.cmu.edu/intelligentbusiness/expertise/genai-principles.pdf
```

The last command downloads the PDF from [CMU](https://www.cmu.edu/intelligentbusiness/expertise/genai-principles.pdf), which is not included in this repository. The first run also downloads the embedding model.

## Usage

```powershell
.venv\Scripts\python.exe agentic_rag_graph.py "Why can ChatGPT give different answers to the same prompt?"
```

That question is answered from the PDF. "What is Agentic RAG?" is not covered by the PDF, so it goes to the web.

To use a different model or PDF, change `MODEL` or `PDF_PATH` in `agentic_rag.py`.

## Files

| File | Contents |
|---|---|
| `agentic_rag_graph.py` | The LangGraph version, with the `check` step |
| `agentic_rag.py` | The tutorial version as a plain script, and the functions both versions share |
| `genai-principles.pdf` | Downloaded during setup. The document it answers from: *Principles of Generative AI* by Karan Singh, CMU |

## Built with

LangGraph, LangChain, CrewAI, FAISS, Ollama (`qwen3.5:9b`), and `all-mpnet-base-v2` embeddings from sentence-transformers.

## Limitations

- The same model writes and checks the answers, so subtle mistakes can get through. The check compares an answer with its source, not with the truth.
- Web search uses `ddgs`, an unofficial free search package, so it can fail at times.
- Only the first 6,000 characters of a web page are read, to fit Ollama's default context window.

## Credits

Based on DataCamp's [Agentic RAG tutorial](https://www.datacamp.com/tutorial/agentic-rag-tutorial) by Bhavishya Pandit. Changes from the tutorial:

- A local Ollama model replaces Groq and Gemini, and `ddgs` replaces Serper.
- The router looks at chunks retrieved for the actual question. The tutorial's router always sees the same chunks.
- The flow is rebuilt as a LangGraph graph, with a step that checks answers and retries.
