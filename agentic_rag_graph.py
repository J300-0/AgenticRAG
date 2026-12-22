"""The agentic RAG flow from agentic_rag.py, rebuilt as a LangGraph graph.

    START -> retrieve -> (PDF answers it?) -- yes ---------------> generate -> check -> END
                                           -- no --> web_search -> generate

If check finds claims that the source does not support, it goes back to generate once.

Usage: python agentic_rag_graph.py "your question"
"""

import sys
from typing import Literal, TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from agentic_rag import (
    MODEL,
    PDF_PATH,
    check_local_knowledge,
    generate_final_answer,
    get_local_content,
    get_web_content,
    setup_vector_db,
    web_sources,
)

MAX_ATTEMPTS = 2
MAX_SOURCE_CHARS = 8000  # keeps the check inside Ollama's 4096-token window


class State(TypedDict, total=False):
    query: str
    context: str  # what the answer is written from
    source: str  # raw text the answer is checked against
    answer: str
    unsupported: list[str]
    attempts: int


class Claim(BaseModel):
    claim: str
    supported: bool


class Verdict(BaseModel):
    claims: list[Claim]


checker = ChatOllama(
    model=MODEL, temperature=0, num_predict=1000, reasoning=False
).with_structured_output(Verdict)

CHECK_PROMPT = """Check an answer against a source text.
List each factual claim in the answer. Mark a claim as supported only if the source text \
states it or directly implies it. Do not use your own knowledge: a claim that is true but \
missing from the source is not supported. Skip statements that the source lacks information.

Source text:
{source}

Answer:
{answer}"""


def web_search(state: State) -> State:
    summary = get_web_content(state["query"])
    return {"context": summary, "source": "\n\n".join(web_sources)[-MAX_SOURCE_CHARS:]}


def generate(state: State) -> State:
    query, context = state["query"], state["context"]
    if state.get("unsupported"):
        # Rewrite from the raw source, since the web summary may contain the bad claim.
        context = state["source"]
        claims = "\n".join(f"- {c}" for c in state["unsupported"])
        query += f"\n\nDo not make these claims, which the context does not support:\n{claims}"
    return {
        "answer": generate_final_answer(context, query),
        "attempts": state.get("attempts", 0) + 1,
    }


def check(state: State) -> State:
    verdict = checker.invoke(
        CHECK_PROMPT.format(source=state["source"], answer=state["answer"])
    )
    return {"unsupported": [c.claim for c in verdict.claims if not c.supported]}


def route(state: State) -> Literal["generate", "web_search"]:
    """Conditional edge: use the PDF chunks if they answer the query, else the web."""
    if check_local_knowledge(state["query"], state["context"]):
        return "generate"
    return "web_search"


def retry_or_finish(state: State) -> Literal["generate", "__end__"]:
    if state["unsupported"] and state["attempts"] < MAX_ATTEMPTS:
        return "generate"
    return END


def build_graph(vector_db):
    def retrieve(state: State) -> State:
        chunks = get_local_content(vector_db, state["query"])
        return {"context": chunks, "source": chunks}

    graph = StateGraph(State)
    graph.add_node("retrieve", retrieve)
    graph.add_node("web_search", web_search)
    graph.add_node("generate", generate)
    graph.add_node("check", check)
    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges("retrieve", route)
    graph.add_edge("web_search", "generate")
    graph.add_edge("generate", "check")
    graph.add_conditional_edges("check", retry_or_finish)
    return graph.compile()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    query = " ".join(sys.argv[1:]) or "What is Agentic RAG?"
    print("Indexing the PDF...")
    app = build_graph(setup_vector_db(PDF_PATH))
    state = {}
    # Each update is {node name: the state fields that node changed}.
    for update in app.stream({"query": query}, stream_mode="updates"):
        for node, changes in update.items():
            state.update(changes)
            print(f"\n[{node}] done")
            for claim in changes.get("unsupported", []):
                print(f"  unsupported: {claim}")
    print(f"\nAnswer:\n{state['answer']}")
    if state["unsupported"]:
        print("\nWarning: the source does not support these claims:")
        for claim in state["unsupported"]:
            print(f"- {claim}")


if __name__ == "__main__":
    main()
