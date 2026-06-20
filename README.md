\# Self-Verifying Research Agent



A research agent built with LangGraph that doesn't just answer questions — it

checks its own citations before finalizing an answer.



\## How it works



The agent runs a loop: \*\*Plan → Research → Draft → Verify Claims → Revise → Decide\*\*



\- \*\*Plan\*\* — breaks the question into a research plan

\- \*\*Research\*\* — searches the web (DuckDuckGo) for relevant sources

\- \*\*Draft\*\* — writes an answer, citing every claim with a source tag like `\[S1]`

\- \*\*Verify Claims\*\* — the key addition: extracts every cited claim using

&#x20; deterministic regex parsing, then checks it against the actual source

&#x20; snippet using the LLM as a focused fact-checker

\- \*\*Revise\*\* — rewrites any claim that didn't hold up, using the real source

&#x20; text as grounding

\- \*\*Decide\*\* — stops once all claims are verified, or after a revision limit

&#x20; (Budget Guard) to prevent infinite loops



\## Why this is different from a standard reflexion agent



Most agentic research loops critique their own \*writing quality\*. This one

adds a verification step that checks the actual \*factual accuracy\* of citations

— catching cases where the model cites a source but slightly overstates or

misrepresents what that source actually said.



\## Bugs found and fixed during development



\- \*\*Citation renumbering across revisions\*\* — the model would sometimes shift

&#x20; which ID pointed to which source after a revision. Fixed by explicitly

&#x20; listing valid source IDs in the revise prompt and forbidding renumbering.

\- \*\*Unsourced claims leaking through\*\* — the model occasionally wrote claims

&#x20; with no citation, marked inline as "\[no source cited]" instead of citing

&#x20; or omitting. Fixed by adding an explicit rule forbidding this pattern.



\## Tech stack



\- LangGraph — agent orchestration and state management

\- LangChain + Ollama — local LLM inference (llama3.2:3b)

\- DuckDuckGo Search — free web search, no API key required

\- Flask — backend API

\- Custom HTML/CSS/JS frontend with live step visualization



\## Running locally



```bash

pip install -r requirements.txt

ollama pull llama3.2:3b

python app.py

```

Then visit `http://127.0.0.1:5000`



\## Project structure

```

├── state.py       # Agent state schema

├── nodes.py       # Plan, Research, Draft, Verify Claims, Revise, Decide

├── graph.py        # Wires nodes into a LangGraph loop with checkpointing

├── app.py          # Flask backend

├── static/index.html  # Custom frontend

```

