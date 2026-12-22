"""Agentic RAG: answer from a local PDF when it covers the question, otherwise from the web.

Based on https://www.datacamp.com/tutorial/agentic-rag-tutorial, using a local
Ollama model and the ddgs search package so that no API keys are needed.

Usage: python agentic_rag.py "your question"
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
# Without this, CrewAI stops after a web search to ask about uploading a trace.
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

from crewai import LLM, Agent, Crew, Task
from crewai.tools import tool
from crewai_tools import ScrapeWebsiteTool
from ddgs import DDGS
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

MODEL = "qwen3.5:9b"
PDF_PATH = Path(__file__).parent / "genai-principles.pdf"
# Ollama's default context window is 4096 tokens and it silently drops what does
# not fit, so scraped pages are cut to leave room for the prompt and the answer.
MAX_PAGE_CHARS = 6000

# Raw text the web agents read, so that an answer can be checked against it.
web_sources = []

# Used for routing and for the final answer.
llm = ChatOllama(model=MODEL, temperature=0, num_predict=500, reasoning=False)

# Used by the CrewAI web agents.
crew_llm = LLM(
    model=f"ollama/{MODEL}",
    temperature=0.7,
    max_tokens=500,
    additional_params={"reasoning_effort": "none"},
)

ROUTER_PROMPT = """You decide whether a text contains the information needed to answer a question.
Reply with exactly one word: Yes or No.

Text: The capital of France is Paris.
Question: What is the capital of France?
Answer: Yes

Text: The population of the United States is over 330 million.
Question: What is the population of China?
Answer: No

Text: {context}
Question: {query}
Answer:"""


def setup_vector_db(pdf_path):
    """Split the PDF into chunks and index them in FAISS."""
    documents = PyPDFLoader(str(pdf_path)).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=50)
    chunks = splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2",
        model_kwargs={"device": "cpu"},  # leave the GPU to Ollama
    )
    return FAISS.from_documents(chunks, embeddings)


def get_local_content(vector_db, query):
    """Return the 5 PDF chunks closest to the query."""
    docs = vector_db.similarity_search(query, k=5)
    return " ".join(doc.page_content for doc in docs)


def check_local_knowledge(query, context):
    """Router: can the PDF text answer the query?"""
    response = llm.invoke(ROUTER_PROMPT.format(context=context, query=query))
    return response.content.strip().lower().startswith("yes")


@tool("web_search")
def web_search(query: str) -> str:
    """Search the web. Returns the title, URL and snippet of the top results."""
    # ddgs tries several search engines; its default 5 s timeout was too short here.
    results = DDGS(timeout=20).text(query, max_results=5)
    text = "\n\n".join(f"{r['title']}\n{r['href']}\n{r['body']}" for r in results)
    web_sources.append(text)
    return text


@tool("scrape_page")
def scrape_page(url: str) -> str:
    """Read the text of the web page at the given URL."""
    text = ScrapeWebsiteTool().run(website_url=url)[:MAX_PAGE_CHARS]
    web_sources.append(text)
    return text


def setup_web_scraping_agent():
    """Two agents in sequence: one finds a page, the other reads and summarizes it."""
    search_agent = Agent(
        role="Expert Web Search Agent",
        goal="Find the most relevant web page for a topic",
        backstory="You are skilled at finding reliable sources on the web.",
        llm=crew_llm,
        allow_delegation=False,
        verbose=True,
    )
    scraper_agent = Agent(
        role="Expert Web Scraper Agent",
        goal="Extract the key information from a web page",
        backstory="You are skilled at reading web pages and summarizing them accurately.",
        llm=crew_llm,
        allow_delegation=False,
        verbose=True,
    )
    search_task = Task(
        description="Search the web for the page that best answers: '{topic}'.",
        expected_output="The URL of the best page and a short summary of why it is relevant.",
        tools=[web_search],
        agent=search_agent,
    )
    scraping_task = Task(
        description=(
            "Scrape the page found in the previous step and summarize what it says "
            "about: '{topic}'. Use only what the page says."
        ),
        expected_output="A summary of the key findings, followed by the source URL.",
        tools=[scrape_page],
        agent=scraper_agent,
    )
    return Crew(
        agents=[search_agent, scraper_agent],
        tasks=[search_task, scraping_task],
        verbose=True,
        memory=False,
    )


def get_web_content(query):
    web_sources.clear()
    return setup_web_scraping_agent().kickoff(inputs={"topic": query}).raw


def generate_final_answer(context, query):
    messages = [
        (
            "system",
            "You are a helpful assistant. Answer the question using only the context below. "
            f"If it does not contain the answer, say so.\n\nContext: {context}",
        ),
        ("human", query),
    ]
    return llm.invoke(messages).content


def process_query(query, vector_db):
    local_context = get_local_content(vector_db, query)
    if check_local_knowledge(query, local_context):
        print("Route: local PDF")
        context = local_context
    else:
        print("Route: web search")
        context = get_web_content(query)
    return generate_final_answer(context, query)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    query = " ".join(sys.argv[1:]) or "What is Agentic RAG?"
    print("Indexing the PDF...")
    vector_db = setup_vector_db(PDF_PATH)
    print(f"\nAnswer:\n{process_query(query, vector_db)}")


if __name__ == "__main__":
    main()
