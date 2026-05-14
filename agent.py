import os
from datetime import datetime
from typing import Annotated, Any
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_tavily import TavilySearch
from langchain_core.callbacks import BaseCallbackHandler
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from typing_extensions import TypedDict

load_dotenv()


class ProgressCallback(BaseCallbackHandler):
    def __init__(self):
        self._llm_calls = 0

    def on_llm_start(self, serialized: dict, prompts: list, **kwargs: Any) -> None:
        self._llm_calls += 1
        if self._llm_calls == 1:
            print("Thinking about what to search for...")
        else:
            print("Analyzing results and building summary...")

    def on_tool_start(self, serialized: dict, input_str: str, **kwargs: Any) -> None:
        # input_str is the raw JSON; extract the query if present
        import json
        try:
            query = json.loads(input_str).get("query", input_str)
        except (ValueError, AttributeError):
            query = input_str
        print(f"  Searching: {query}")

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        print("  Results retrieved.")


class State(TypedDict):
    messages: Annotated[list, add_messages]


def create_agent():
    search = TavilySearch(max_results=6)
    tools = [search]

    llm = ChatAnthropic(model="claude-opus-4-6").bind_tools(tools)

    def agent_node(state: State):
        return {"messages": [llm.invoke(state["messages"])]}

    graph = StateGraph(State)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")

    return graph.compile()


def _system_prompt() -> str:
    today = datetime.now().strftime("%B %d, %Y")
    return f"""You are a news research assistant. Today's date is {today}.

When asked about top news for a country or region over a time period:
1. Use the search tool multiple times with varied, targeted queries to find the most important stories
2. Try queries like: "[country] top news [month year]", "[country] current affairs", "[country] latest news"
3. Cover different areas: politics, economy, international relations, society, major events
4. Calculate the correct start date based on today's date and the requested number of days

Format your final response as:
- A brief one-line intro stating the country and time period covered
- Numbered list of top stories, each with a bold headline and 2-3 sentence summary
- Group related stories under topic headers if there are many

Be comprehensive but concise. Focus only on significant, recent developments."""


class QueueCallback(BaseCallbackHandler):
    def __init__(self, q):
        self._q = q
        self._llm_calls = 0

    def on_llm_start(self, serialized: dict, prompts: list, **kwargs: Any) -> None:
        self._llm_calls += 1
        msg = "Thinking about what to search for..." if self._llm_calls == 1 else "Analyzing results and building summary..."
        self._q.put({"type": "progress", "message": msg})

    def on_tool_start(self, serialized: dict, input_str: str, **kwargs: Any) -> None:
        import json as _json
        try:
            query = _json.loads(input_str).get("query", input_str)
        except (ValueError, AttributeError):
            query = input_str
        self._q.put({"type": "progress", "message": f"Searching: {query}"})

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        self._q.put({"type": "progress", "message": "Results retrieved."})


def run_agent_with_queue(query: str, q) -> None:
    try:
        agent = create_agent()
        result = agent.invoke(
            {"messages": [("system", _system_prompt()), ("human", query)]},
            config={"callbacks": [QueueCallback(q)]},
        )
        q.put({"type": "done", "result": result["messages"][-1].content})
    except Exception as e:
        q.put({"type": "error", "message": str(e)})


def run_agent(query: str) -> str:
    agent = create_agent()
    result = agent.invoke(
        {"messages": [("system", _system_prompt()), ("human", query)]},
        config={"callbacks": [ProgressCallback()]},
    )
    return result["messages"][-1].content
