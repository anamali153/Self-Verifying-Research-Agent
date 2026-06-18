from nodes import research_node, draft_node, critique_node

test_state = {
    "question": "what are the health benefits of intermittent fasting",
    "sources": [],
    "plan": "1. Look up weight loss effects 2. Look up metabolic/insulin effects 3. Look up heart health effects"
}

# Step 1: Research
research_result = research_node(test_state)
test_state["sources"] = research_result["sources"]

# Step 2: Draft
draft_result = draft_node(test_state)
test_state["draft"] = draft_result["draft"]

# Step 3: Critique
critique_result = critique_node(test_state)

print("\n=== CRITIQUE RESULT ===")
print(critique_result["critique"])