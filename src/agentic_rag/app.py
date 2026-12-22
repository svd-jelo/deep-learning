from src.agentic_rag.retriever import basic_guest_info_retriever, detailed_guest_info_retriever
from src.agentic_rag.tools import search_web, get_weather, get_hub_stats
from src.agentic_rag.utils import pretty_print_clean
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage
from langgraph.prebuilt import ToolNode
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import tools_condition
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from pathlib import Path
import os

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ENV_PATH = ROOT_DIR / '.env'
load_dotenv(ENV_PATH)

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]

base_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", api_key=os.environ.get("GEMINI_API_KEY"))
tools = [
    basic_guest_info_retriever,
    detailed_guest_info_retriever,
    search_web,
    get_weather,
    get_hub_stats,
]

def assistant(state: AgentState):
    return {
        'messages': [base_llm.bind_tools(tools).invoke(state['messages'])]
    }

builder = StateGraph(AgentState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "assistant")
builder.add_conditional_edges(
    "assistant",
    tools_condition,
)
builder.add_edge("tools", "assistant")

alfred = builder.compile()

query = "I need to speak with 'Dr. Nikola Tesla' about recent advancements in wireless energy. Can you help me prepare for this conversation?"
response = alfred.invoke({'messages': query})

for m in response['messages']:
    pretty_print_clean(m)