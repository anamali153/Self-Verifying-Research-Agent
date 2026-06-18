from langchain_ollama import ChatOllama
from ddgs import DDGS
from state import AgentState, Source, Claim

# The local model running via Ollama
llm = ChatOllama(model="llama3.2:3b", temperature=0.3)


def plan_node(state: AgentState) -> dict:
    """
    Takes the user's question and creates a research plan —
    a short list of what needs to be looked up.
    """
    prompt = f"""You are a research planner. Given this question, write a short
research plan: 2-4 bullet points of what specifically needs to be searched
to answer it well. Be concise.

Question: {state['question']}

Research plan:"""

    response = llm.invoke(prompt)
    plan_text = response.content

    print("\n=== PLAN ===")
    print(plan_text)

    return {"plan": plan_text}



def research_node(state: AgentState) -> dict:
    """
    Takes the research plan and actually searches the web using DuckDuckGo.
    Appends new sources to whatever's already been found.
    """
    query = state["question"]
    existing_sources = state.get("sources", [])

    print(f"\n=== RESEARCHING: {query} ===")

    results = DDGS().text(query, max_results=4)

    new_sources = []
    start_index = len(existing_sources) + 1

    for i, r in enumerate(results):
        source: Source = {
            "id": f"S{start_index + i}",
            "title": r.get("title", ""),
            "url": r.get("href", ""),
            "snippet": r.get("body", "")
        }
        new_sources.append(source)
        print(f"  [{source['id']}] {source['title']}")

    all_sources = existing_sources + new_sources

    return {"sources": all_sources}



def draft_node(state: AgentState) -> dict:
    """
    Writes a draft answer using the question, plan, and sources found so far.
    Every claim should reference a source ID like [S1].
    """
    sources_text = "\n\n".join(
        f"[{s['id']}] {s['title']}\n{s['snippet']}"
        for s in state["sources"]
    )

    prompt = f"""You are writing a research answer. Use ONLY the sources below.
Every factual claim or statistic MUST end with a citation like [S1] or [S2]
matching the source it came from. Do not invent facts not found in the sources.

Question: {state['question']}

Research plan:
{state['plan']}

Sources:
{sources_text}

Write a clear, well-organized answer (3-5 sentences) with citations:"""

    response = llm.invoke(prompt)
    draft_text = response.content

    print("\n=== DRAFT ===")
    print(draft_text)

    return {"draft": draft_text}