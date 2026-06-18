from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import uuid
from graph import build_graph

app = Flask(__name__, static_folder="static")
CORS(app)

agent = build_graph()


@app.route("/")
def home():
    return send_from_directory("static", "index.html")


@app.route("/api/research", methods=["POST"])
def research():
    data = request.get_json()
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Question is required"}), 400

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

    steps_log = []

    for step in agent.stream(initial_state, config):
        node_name = list(step.keys())[0]
        node_output = step[node_name]
        steps_log.append({"node": node_name, "output": _serialize(node_output)})

    final_state = agent.get_state(config).values

    return jsonify({
        "thread_id": thread_id,
        "final_answer": final_state.get("final_answer", ""),
        "sources": final_state.get("sources", []),
        "claims": final_state.get("claims", []),
        "revision_count": final_state.get("revision_count", 0),
        "steps": steps_log
    })


def _serialize(obj):
    """Converts node output into something JSON-safe."""
    if isinstance(obj, dict):
        return {k: _serialize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialize(v) for v in obj]
    return obj


if __name__ == "__main__":
    app.run(debug=True, port=5000)