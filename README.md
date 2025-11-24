# Groq + LangChain Learning Guide Generator

This small project demonstrates how to use a LangChain `PromptTemplate` together
with a minimal Groq API client to generate step-by-step learning guides.

Usage

1. Install dependencies (recommended in a virtualenv):

```powershell
python -m pip install -r requirements.txt
```

2. Set environment variables to call the real Groq API (optional):

```powershell
$env:GROQ_API_URL = 'https://api.groq.example/v1/your-model-endpoint'
$env:GROQ_API_KEY = 'sk-...'
```

If you do not set `GROQ_API_KEY` and `GROQ_API_URL`, the script will return a simulated
response so you can test locally.

3. Run the generator:

```powershell
python playlist_generator.py "machine learning" mid
```

Files

- `playlist_generator.py`: main library and CLI. Exposes `generate_guide(topic, proficiency)`.
- `test.py`: example/test runner.
- `requirements.txt`: Python dependencies.

Notes

- The Groq API surface may differ; set `GROQ_API_URL` to match your provider's URL.
- The code is intentionally minimal. For production use, add retries, logging, and
  better schema validation of responses.
