"""LangGraph workflow — wires Supervisor + 5 agents into a stateful graph."""

from langgraph.graph import StateGraph, END
from state import AgentState

from agents.supervisor import create_supervisor
from agents.extractor import extractor_node
from agents.analyzer import analyzer_node
from agents.statistician import statistician_node
from agents.predictor import predictor_node
from agents.visualizer import visualizer_node


def route_next(state: AgentState) -> str:
    """Route to the next agent based on supervisor's decision."""
    next_agent = state.get("next_agent", "FINISH")
    if next_agent == "FINISH" or next_agent == "finish":
        return END
    return next_agent


def build_graph():
    """Build and compile the multi-agent LangGraph workflow."""

    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("supervisor", create_supervisor)
    workflow.add_node("extractor", extractor_node)
    workflow.add_node("analyzer", analyzer_node)
    workflow.add_node("statistician", statistician_node)
    workflow.add_node("predictor", predictor_node)
    workflow.add_node("visualizer", visualizer_node)

    # Entry point: always start with supervisor
    workflow.set_entry_point("supervisor")

    # Supervisor routes to agents
    workflow.add_conditional_edges(
        "supervisor",
        route_next,
        {
            "extractor": "extractor",
            "analyzer": "analyzer",
            "statistician": "statistician",
            "predictor": "predictor",
            "visualizer": "visualizer",
            END: END,
        }
    )

    # All agents report back to supervisor after completing
    for agent_name in ["extractor", "analyzer", "statistician", "predictor", "visualizer"]:
        workflow.add_edge(agent_name, "supervisor")

    # Compile with memory (checkpointer can be added for persistence)
    graph = workflow.compile()
    return graph


# Pre-built graph instance
app = build_graph()
