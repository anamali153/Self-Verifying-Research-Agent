from typing import TypedDict, List, Dict


class Source(TypedDict):
    """A single search result the agent found."""
    id: str          # e.g. "S1", "S2" — used for citations
    title: str
    url: str
    snippet: str      # the actual text content we'll verify claims against


class Claim(TypedDict):
    """A factual claim extracted from the draft, for verification."""
    text: str         # the claim itself, e.g. "inflation rose 8%"
    source_id: str     # which source it claims to come from
    verified: bool      # did it actually match the source?
    note: str          # explanation if it didn't match


class AgentState(TypedDict):
    question: str              # the user's original question
    plan: str                  # the agent's research plan
    sources: List[Source]       # everything found so far
    draft: str                  # current draft answer
    critique: str               # feedback on the draft's quality
    claims: List[Claim]          # extracted claims + verification results
    revision_count: int          # how many loops we've done
    max_revisions: int           # safety limit (Budget Guard)
    final_answer: str            # the answer once we're done
    done: bool                   # whether the loop should stop