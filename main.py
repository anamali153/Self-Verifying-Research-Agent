import uuid
from graph import build_graph

agent = build_graph()


def run_new_research(question: str):
    """Starts a brand new research session."""
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "question": question,
        "plan": "",
        "sources": [],
        "draft": "",
        "critique": "",
        "claims": [],
        "revision_count": 0,
        "max_revisions": 2,
        "final_answer": "",
        "done": False
    }

    print(f"\n{'='*60}")
    print(f"Starting research session: {thread_id}")
    print(f"(save this ID if you want to resume later)")
    print(f"{'='*60}")

    final_state = None
    for step in agent.stream(initial_state, config):
        final_state = step

    print_final_answer(thread_id, config)


def resume_research(thread_id: str):
    """Resumes a previously saved session using its thread_id."""
    config = {"configurable": {"thread_id": thread_id}}

    print(f"\n{'='*60}")
    print(f"Resuming session: {thread_id}")
    print(f"{'='*60}")

    current_state = agent.get_state(config)

    if current_state is None or not current_state.values:
        print("No saved progress found for that ID.")
        return

    if current_state.values.get("done"):
        print("\nThis session already finished. Here's the saved answer:\n")
        print(current_state.values.get("final_answer", "No final answer saved."))
        return

    for step in agent.stream(None, config):
        pass

    print_final_answer(thread_id, config)


def print_final_answer(thread_id: str, config: dict):
    """Pulls the final state and displays the answer with sources."""
    final = agent.get_state(config).values

    print(f"\n{'='*60}")
    print("FINAL ANSWER")
    print(f"{'='*60}")
    print(final.get("final_answer", "No answer generated."))

    print(f"\n{'='*60}")
    print("SOURCES")
    print(f"{'='*60}")
    for s in final.get("sources", []):
        print(f"[{s['id']}] {s['title']}")
        print(f"     {s['url']}")

    print(f"\nThread ID for reference: {thread_id}")


if __name__ == "__main__":
    print("Research Agent — type your question, or 'resume <thread_id>' to continue a past session.")
    user_input = input("\n> ").strip()

    if user_input.lower().startswith("resume "):
        thread_id = user_input.split(" ", 1)[1].strip()
        resume_research(thread_id)
    else:
        run_new_research(user_input)