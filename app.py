import json
import os
import threading
import uuid
from datetime import datetime
from queue import Queue
from threading import Thread

from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request

from agent import run_agent_with_queue

load_dotenv()

app = Flask(__name__)

SESSIONS_FILE = "sessions.json"
_lock = threading.Lock()


def load_sessions() -> dict:
    with _lock:
        if os.path.exists(SESSIONS_FILE):
            with open(SESSIONS_FILE) as f:
                return json.load(f)
        return {}


def save_sessions(sessions: dict) -> None:
    with _lock:
        with open(SESSIONS_FILE, "w") as f:
            json.dump(sessions, f, indent=2)


def make_title(query: str) -> str:
    q = query.strip()
    for prefix in ("tell me ", "what are ", "give me ", "show me ", "get me ", "please "):
        if q.lower().startswith(prefix):
            q = q[len(prefix):]
            break
    q = q[0].upper() + q[1:] if q else q
    return q[:45] + ("…" if len(q) > 45 else "")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/sessions")
def get_sessions():
    sessions = load_sessions()
    return jsonify(list(sessions.values()))


@app.route("/api/session", methods=["POST"])
def create_session():
    session_id = str(uuid.uuid4())[:8]
    sessions = load_sessions()
    sessions[session_id] = {
        "id": session_id,
        "title": "New Session",
        "query": None,
        "result": None,
        "created_at": datetime.now().isoformat(),
    }
    save_sessions(sessions)
    return jsonify({"id": session_id})


@app.route("/api/session/<session_id>")
def get_session(session_id):
    sessions = load_sessions()
    session = sessions.get(session_id)
    if not session:
        return jsonify({"error": "Not found"}), 404
    return jsonify(session)


@app.route("/api/session/<session_id>/run")
def run_session(session_id):
    query = request.args.get("query", "").strip()
    if not query:
        return jsonify({"error": "No query provided"}), 400

    sessions = load_sessions()
    if session_id not in sessions:
        return jsonify({"error": "Session not found"}), 404

    sessions[session_id]["query"] = query
    sessions[session_id]["title"] = make_title(query)
    save_sessions(sessions)

    q = Queue()
    Thread(target=run_agent_with_queue, args=(query, q), daemon=True).start()

    def generate():
        while True:
            event = q.get()
            yield f"data: {json.dumps(event)}\n\n"
            if event["type"] in ("done", "error"):
                if event["type"] == "done":
                    s = load_sessions()
                    if session_id in s:
                        s[session_id]["result"] = event["result"]
                        save_sessions(s)
                break

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    app.run(debug=True, threaded=True)
