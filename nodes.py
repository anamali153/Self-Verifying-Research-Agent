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
    plan_text = response.content.strip()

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

    prompt = f"""Write a research answer using ONLY the sources below.
Every factual claim must end with a citation like [S1] or [S2].

Question: {state['question']}

Research plan:
{state['plan']}

Sources:
{sources_text}

STRICT OUTPUT RULES:
- Output ONLY the answer text itself.
- Do NOT include any notes, explanations, or comments about your own process.
- Do NOT write phrases like "Note:", "I've followed the instructions", or similar.
- Do NOT use markdown headers or bullet points — plain sentences only.
- Start directly with the first sentence of the answer.

Answer:"""

    response = llm.invoke(prompt)
    draft_text = response.content.strip()

    print("\n=== DRAFT ===")
    print(draft_text)

    return {"draft": draft_text}


def critique_node(state: AgentState) -> dict:
    """
    Acts as a strict editor reviewing the draft. Identifies gaps,
    missing citations, or weak areas that need improvement.
    """
    prompt = f"""Review this research answer carefully, sentence by sentence.

Question: {state['question']}

Draft:
{state['draft']}

Check each sentence for a citation tag like [S1], [S2], etc.
Before claiming a citation is missing, re-read the exact sentence text again to confirm.

If the draft is genuinely good with no issues, respond with exactly: GOOD
Otherwise, list ONLY real, confirmed problems, each on its own line:"""

    response = llm.invoke(prompt)
    critique_text = response.content.strip()

    print("\n=== CRITIQUE ===")
    print(critique_text)

    return {"critique": critique_text}


import re


def extract_claims(draft: str) -> list:
    """
    Splits the draft into sentences and pairs each one with the
    source ID(s) it cites, e.g. 'X happened [S1].' -> claim + S1.
    """
    sentences = re.split(r'(?<=[.!?])\s+', draft.strip())
    extracted = []

    for sentence in sentences:
        citation_matches = re.findall(r'\[S(\d+)\]', sentence)
        if citation_matches:
            for cite_num in citation_matches:
                extracted.append({
                    "text": sentence,
                    "source_id": f"S{cite_num}"
                })

    return extracted


def verify_claims_node(state: AgentState) -> dict:
    """
    The key differentiator of this project: takes every cited claim
    in the draft and checks whether the source's actual snippet
    plausibly supports it, using the LLM as a focused fact-checker
    rather than trusting citations blindly.
    """
    raw_claims = extract_claims(state["draft"])
    sources_by_id = {s["id"]: s for s in state["sources"]}

    verified_claims: list[Claim] = []

    print("\n=== VERIFYING CLAIMS ===")

    for raw_claim in raw_claims:
        source_id = raw_claim["source_id"]
        source = sources_by_id.get(source_id)

        if not source:
            # Citation points to a source that doesn't exist — definite problem
            verified_claims.append({
                "text": raw_claim["text"],
                "source_id": source_id,
                "verified": False,
                "note": f"Citation {source_id} does not exist in sources"
            })
            print(f"  ✗ [{source_id}] INVALID — source not found")
            continue

        check_prompt = f"""Source snippet: "{source['snippet']}"

Claim made: "{raw_claim['text']}"

Does the source snippet support this claim? Answer with exactly one word:
YES, NO, or PARTIAL. Then a 5-10 word reason.

Answer:"""

        response = llm.invoke(check_prompt)
        answer = response.content.strip()

        is_verified = answer.upper().startswith("YES")

        verified_claims.append({
            "text": raw_claim["text"],
            "source_id": source_id,
            "verified": is_verified,
            "note": answer
        })

        status = "✓" if is_verified else "✗"
        print(f"  {status} [{source_id}] {answer[:80]}")

    return {"claims": verified_claims}