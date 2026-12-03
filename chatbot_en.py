"""
Hybrid educational chatbot (English) - Ollama backend
1) Rule-based matching on a knowledge base (fast, accurate)
2) Fallback to a small local LLM served by Ollama

Setup:
    1) Install Ollama from https://ollama.com
    2) ollama pull qwen2.5:1.5b
Run:
    python chatbot_en.py
"""
import json
import urllib.error
import urllib.request

# ---------------- Settings ----------------
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen2.5:1.5b"      # weaker/faster: "qwen2.5:0.5b"
MAX_TOKENS = 200
NUM_CTX = 1024
RULE_THRESHOLD = 2          # minimum keyword score to answer without the LLM

# ---------------- Knowledge base (edit / extend this) ----------------
KB = [
    {
        "topic": "Variables",
        "keywords": ["variable", "variables"],
        "answer": "A variable is a name that points to a value stored in memory. "
                  "Example: x = 5 or name = 'Ali'. Python figures out the type automatically.",
    },
    {
        "topic": "Loops",
        "keywords": ["loop", "loops", "for", "while", "repeat", "iteration"],
        "answer": "A for loop repeats over known items: for i in range(5): print(i). "
                  "A while loop repeats as long as a condition is true: while x < 5: x += 1.",
    },
    {
        "topic": "Functions",
        "keywords": ["function", "functions", "def", "return"],
        "answer": "A function is a reusable block of code: def add(a, b): return a + b. "
                  "Call it with add(2, 3) and it returns 5.",
    },
    {
        "topic": "Lists",
        "keywords": ["list", "lists", "append", "array"],
        "answer": "A list stores several items: nums = [1, 2, 3]. "
                  "Add an item with nums.append(4) and read the first one with nums[0].",
    },
]

# ---------------- Matching ----------------
def normalize(text: str) -> str:
    import re
    return re.sub(r"[^a-z0-9\s]", " ", text.lower())

def score_entry(tokens, entry):
    score = 0
    for kw in entry["keywords"]:
        if kw in tokens:
            score += 2                      # exact word match
        elif any(t.startswith(kw) or kw.startswith(t) for t in tokens if len(t) > 3):
            score += 1                      # partial match (plurals, endings)
    return score

def retrieve(question: str, top_k: int = 2):
    tokens = normalize(question).split()
    scored = [(score_entry(tokens, e), e) for e in KB]
    scored = [s for s in scored if s[0] > 0]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]

# ---------------- LLM via Ollama ----------------
SYSTEM = (
    "You are an educational assistant. Answer clearly and briefly in English. "
    "If reference information is provided, rely on it. "
    "If you are not sure, say 'I don't know' and do not make things up."
)

def stream_llm(question: str, context_entries):
    """Yields the model's answer piece by piece."""
    context = "\n".join(f"- {e['answer']}" for _, e in context_entries)
    user_msg = question
    if context:
        user_msg = f"Reference information:\n{context}\n\nQuestion: {question}"

    payload = json.dumps({
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        "stream": True,
        "options": {"temperature": 0.3, "num_predict": MAX_TOKENS, "num_ctx": NUM_CTX},
    }).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL, data=payload, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for line in resp:
                if not line.strip():
                    continue
                data = json.loads(line.decode("utf-8"))
                if "error" in data:
                    yield f"[Ollama error: {data['error']}]"
                    return
                piece = data.get("message", {}).get("content")
                if piece:
                    yield piece
                if data.get("done"):
                    return
    except urllib.error.HTTPError as e:
        if e.code == 404:
            yield f"[Model not found. Run in a terminal: ollama pull {MODEL}]"
        else:
            yield f"[Ollama HTTP error {e.code}]"
    except urllib.error.URLError:
        yield ("[Cannot reach Ollama. Install it from https://ollama.com, "
               f"then run: ollama pull {MODEL}]")

# ---------------- CLI loop ----------------
def main():
    print("Educational bot - type 'exit' to quit\n")
    while True:
        q = input("You: ").strip()
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            break
        hits = retrieve(q)
        if hits and hits[0][0] >= RULE_THRESHOLD:
            print("Bot:", hits[0][1]["answer"])
        else:
            print("Bot: ", end="")
            for piece in stream_llm(q, hits):
                print(piece, end="", flush=True)
            print()

if __name__ == "__main__":
    main()
