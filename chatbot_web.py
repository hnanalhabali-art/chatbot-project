"""
Web UI for the hybrid chatbot (Ollama backend).
Needs chatbot_en.py in the same folder.

Install:  pip install flask
Run:      python chatbot_web.py   (opens http://127.0.0.1:8000 automatically)
"""
import threading
import webbrowser

from flask import Flask, Response, request, stream_with_context

import chatbot_en as cb

app = Flask(__name__)
llm_lock = threading.Lock()   # one model request at a time (weak hardware)

HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Educational Bot</title>
<style>
  :root { --bg:#f5f6f8; --card:#fff; --text:#1d1f23; --user:#2563eb; --bot:#e8eaee; --border:#d5d8de; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#14161a; --card:#1d2025; --text:#e8eaee; --user:#3b82f6; --bot:#2a2e35; --border:#363b44; }
  }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, Segoe UI, sans-serif; background:var(--bg); color:var(--text);
         height:100vh; display:flex; justify-content:center; }
  .app { width:100%; max-width:760px; display:flex; flex-direction:column; height:100vh; padding:16px; }
  h1 { font-size:18px; margin:0 0 12px; }
  #chat { flex:1; overflow-y:auto; background:var(--card); border:1px solid var(--border);
          border-radius:12px; padding:14px; display:flex; flex-direction:column; gap:10px; }
  .msg { max-width:85%; padding:10px 14px; border-radius:14px; white-space:pre-wrap; line-height:1.5; word-wrap:break-word; }
  .user { align-self:flex-end; background:var(--user); color:#fff; }
  .bot  { align-self:flex-start; background:var(--bot); }
  .row { display:flex; gap:8px; margin-top:12px; }
  input { flex:1; padding:12px 14px; border-radius:10px; border:1px solid var(--border);
          background:var(--card); color:var(--text); font-size:15px; }
  button { padding:0 20px; border:0; border-radius:10px; background:var(--user); color:#fff; font-size:15px; cursor:pointer; }
  button:disabled { opacity:.5; cursor:wait; }
</style>
</head>
<body>
<div class="app">
  <h1>Educational Bot</h1>
  <div id="chat">
    <div class="msg bot">Hi! Ask me about variables, loops, functions or lists. Anything else goes to the AI model (slower).</div>
  </div>
  <div class="row">
    <input id="q" placeholder="Type your question..." autocomplete="off" autofocus>
    <button id="send">Send</button>
  </div>
</div>
<script>
  const chat = document.getElementById('chat');
  const input = document.getElementById('q');
  const btn = document.getElementById('send');

  function addMsg(text, cls) {
    const d = document.createElement('div');
    d.className = 'msg ' + cls;
    d.textContent = text;
    chat.appendChild(d);
    chat.scrollTop = chat.scrollHeight;
    return d;
  }

  async function send() {
    const text = input.value.trim();
    if (!text) return;
    addMsg(text, 'user');
    const bot = addMsg('...', 'bot');
    input.value = '';
    btn.disabled = true;
    let first = true;
    try {
      const res = await fetch('/chat', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({message: text})
      });
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      while (true) {
        const {done, value} = await reader.read();
        if (done) break;
        if (first) { bot.textContent = ''; first = false; }
        bot.textContent += dec.decode(value, {stream: true});
        chat.scrollTop = chat.scrollHeight;
      }
    } catch (e) {
      bot.textContent = 'Error: ' + e;
    }
    btn.disabled = false;
    input.focus();
  }

  btn.addEventListener('click', send);
  input.addEventListener('keydown', e => { if (e.key === 'Enter') send(); });
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return Response(HTML, mimetype="text/html")


def generate(question: str):
    hits = cb.retrieve(question)
    if hits and hits[0][0] >= cb.RULE_THRESHOLD:
        yield hits[0][1]["answer"]                      # rule-based, instant
        return
    with llm_lock:
        yield from cb.stream_llm(question, hits)        # LLM fallback via Ollama


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    question = (data.get("message") or "").strip()
    if not question:
        return Response("Please type a question.", mimetype="text/plain")
    return Response(
        stream_with_context(generate(question)),
        mimetype="text/plain",
        headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
    )


if __name__ == "__main__":
    PORT = 8000
    threading.Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()
    app.run(host="127.0.0.1", port=PORT, debug=False, threaded=True)
