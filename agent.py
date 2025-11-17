from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
import operator
import os
from dotenv import load_dotenv

load_dotenv()

# Define the state
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    next: str

# Initialize the LLM
llm = ChatOpenAI(
    model="openai/gpt-oss-20b:free",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"]
)

# Define agent nodes
def chatbot(state: AgentState):
    """Main chatbot node"""
    response = llm.invoke(state["messages"])
    return {
        "messages": [response],
        "next": "end"
    }

def create_graph():
    """Create the LangGraph workflow"""
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("chatbot", chatbot)
    
    # Set entry point
    workflow.set_entry_point("chatbot")
    
    # Add edges
    workflow.add_edge("chatbot", END)
    
    # Compile the graph
    return workflow.compile()

# Create the graph instance
graph = create_graph()

def run_agent(message: str):
    """Run the agent with a message"""
    initial_state = {
        "messages": [HumanMessage(content=message)],
        "next": "chatbot"
    }
    
    result = graph.invoke(initial_state)
    return result["messages"][-1].content