

## Educational Chatbot
A hybrid educational chatbot:
- Rule-based answers from a knowledge base (fast, accurate).
- A small local LLM (Qwen2.5 1.5B via Ollama) as a fallback for other questions.
- Runs in the browser, designed for weak hardware (4 GB RAM).

### Setup
1. Install Ollama from https://ollama.com
2. Download the model: ollama pull qwen2.5:1.5b
3. Install Flask: pip install flask
4. Run: python chatbot_web.py
5. Open http://127.0.0.1:8000 (it opens automatically)

### Customize
Edit the KB list in chatbot_en.py to add your own topics and answers.
