from nodes import research_node

test_state = {
    "question": "what are the health benefits of intermittent fasting",
    "sources": []
}

result = research_node(test_state)

print("\n=== FULL RESULT ===")
for source in result["sources"]:
    print(f"\nID: {source['id']}")
    print(f"Title: {source['title']}")
    print(f"URL: {source['url']}")
    print(f"Snippet: {source['snippet'][:150]}...")