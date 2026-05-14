# News Agent with LangGraph + Pydantic Evals

A simple agentic system that searches the internet and summarizes top current affairs news for any country or region over a specified time window. Available as both a web app and a CLI tool.

## How it works

The agent uses a LangGraph ReAct loop: it repeatedly calls a Tavily web search tool until it has gathered enough news, then synthesizes everything into a structured summary. Claude `claude-opus-4-6` drives the reasoning.

![LangGraph agent graph](graph.png)

Pydantic Evals provides a regression test suite so you can catch quality drops when changing the agent's prompt, model, or search strategy.

## Setup

**1. Create and activate a virtual environment**

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Create your `.env` file**

```bash
cp .env.example .env
```

Then fill in both keys:

```
ANTHROPIC_API_KEY=...   # https://console.anthropic.com
TAVILY_API_KEY=...      # https://tavily.com (free tier: 1,000 searches/month)
```

## Web app

```bash
python app.py
```

Open `http://localhost:5000`. The UI lets you:
- Start new sessions with the **+ New Session** button
- Type any news query and watch live progress as the agent searches
- Browse past sessions in the sidebar — each one is saved with a title and the full result

## CLI

**Interactive mode**

```bash
python main.py
```

**One-shot**

```bash
python main.py "Tell me the top news for Canada in the last 7 days"
python main.py "What are the major stories from Japan in the last 14 days?"
python main.py "Key news from Southeast Asia in the last 3 days"
```

## Running evals

```bash
python evals.py
```

This runs 4 test cases (Canada, UK, Japan, Southeast Asia) and scores each response with three evaluators:

| Evaluator | What it checks |
|---|---|
| `CountryMentioned` | Country name appears in the output |
| `HasMultipleStories` | At least N distinct news items found |
| `NewsQualityJudge` | LLM judge (Haiku) scores relevance & quality 0–1 |

Run evals after any change to the prompt, model, or search config to detect regressions.

## Project structure

```
app.py              # Flask web app
agent.py            # LangGraph agent (search tool + Claude)
evals.py            # Pydantic evals test suite + evaluators
main.py             # CLI entry point
templates/
  index.html        # Web UI
requirements.txt
.env.example
```
