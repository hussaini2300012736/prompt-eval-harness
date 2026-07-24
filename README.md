# eval-harness

A lightweight FastAPI service for rubric-based heuristic scoring of LLM prompt/response pairs. No external AI APIs required — scoring is performed entirely locally using text heuristics.

## Why Prompt/Response Evaluation Matters

As large language models become integrated into production systems, reliably measuring output quality becomes critical. Evaluating LLM responses helps you:

- **Catch hallucinations** before they reach users
- **Compare model versions** or prompt strategies quantitatively
- **Set quality gates** in automated pipelines
- **Debug regressions** when prompts are tweaked
- **Build trust** with stakeholders through measurable quality metrics

eval-harness scores responses across three dimensions — **relevance**, **factuality**, and **clarity** — on a 1–5 scale, along with an overall average and a human-readable reasoning string. The heuristics cover keyword overlap, hedging language detection, contradiction checking, sentence structure analysis, and more.

## Setup

```bash
# 1. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate       # Linux / macOS
# .\venv\Scripts\activate      # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the server
uvicorn main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`.

OpenAPI docs are available at `http://localhost:8000/docs`.

## Running Tests

```bash
# With the virtual environment activated
pip install pytest          # if not already installed
pytest test_scorer.py -v
```

## Example API Calls

### 1. Evaluate a single prompt/response pair

```bash
curl -s http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Explain the difference between TCP and UDP in networking.",
    "response": "TCP (Transmission Control Protocol) is connection-oriented and guarantees reliable, in-order delivery of data. It retransmits lost packets and is ideal for web browsing, email, and file transfers where data integrity is critical. UDP (User Datagram Protocol), on the other hand, is connectionless and sends datagrams without guarantees about delivery or ordering. This makes UDP faster and suitable for real-time applications like video streaming, online gaming, and VoIP where low latency matters more than perfect reliability."
  }' | python3 -m json.tool
```

### 2. Batch evaluate multiple cases

```bash
curl -s http://localhost:8000/batch \
  -H "Content-Type: application/json" \
  -d '{
    "cases": [
      {
        "prompt": "What is the capital of Australia?",
        "response": "The capital of Australia is Sydney. It is the largest city and home to the famous Opera House.",
        "expected_topic": "geography"
      },
      {
        "prompt": "What are the health benefits of a Mediterranean diet?",
        "response": "I think the Mediterranean diet is probably good for you. Maybe it helps with heart health or something like that. I am not really sure about the specific benefits.",
        "expected_topic": "health and nutrition"
      },
      {
        "prompt": "Describe the plot of Shakespeare'\''s Hamlet.",
        "response": "Hamlet is a play by Shakespeare.",
        "expected_topic": "literature"
      }
    ]
  }' | python3 -m json.tool
```

### 3. Health check

```bash
curl -s http://localhost:8000/health | python3 -m json.tool
```

## Sample Cases

The repository includes `sample_cases.json` with 5 prompt/response pairs covering different quality levels:

| # | Type              | Description                                                  |
|---|-------------------|--------------------------------------------------------------|
| 1 | Great answer      | Comprehensive, accurate, well-structured TCP vs UDP explainer |
| 2 | Hallucinated      | Confidently wrong — says Sydney is Australia's capital        |
| 3 | Off-topic/hedging | Vague, heavy hedging language, doesn't really answer          |
| 4 | Too short         | Single sentence with minimal effort                           |
| 5 | Verbose & correct | Detailed Linux password reset guide, correct but very long    |

To batch-demo with the sample file:

```bash
curl -s http://localhost:8000/batch \
  -H "Content-Type: application/json" \
  -d "{\"cases\": $(cat sample_cases.json)}" | python3 -m json.tool
```

## Project Structure

```
eval-harness/
├── main.py            # FastAPI application with routes
├── scorer.py          # Heuristic scoring functions (easy to extend)
├── sample_cases.json  # 5 demo prompt/response pairs
├── test_scorer.py     # Unit tests for scorer.py
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

## Extending the Scorer

To add a new scoring dimension or tweak the heuristics, edit `scorer.py`:

1. Add a new function like `score_custom(prompt, response) -> tuple[int, str]`
2. Call it from the `evaluate()` function and include the result in the returned dict
3. The overall score will automatically recalculate as the average of all dimensions

## License

MIT
