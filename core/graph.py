from functools import partial
from typing import Dict, Optional

from langgraph.graph import END, StateGraph

from core.prompts import PromptConfig
from core.state import PipelineState
from core.nodes.load_gnn import load_gnn_node
from core.nodes.score import score_node
from core.nodes.pos_report import pos_report_node
from core.nodes.neg_report import neg_report_node
from core.nodes.attach_conf import attach_conf_node
from core.nodes.final_judge import final_judge_node
from core.nodes.format_output import format_output_node


def build_app(
    *,
    prompt_config: Optional[PromptConfig] = None,
    gnn_params: Optional[Dict] = None,
    final_judge_params: Optional[Dict] = None,
    output_params: Optional[Dict] = None,
) -> StateGraph:
    """构建 LangGraph 应用，节点通过 partial 注入配置。"""
    prompt_cfg = prompt_config or PromptConfig()
    gnn_kwargs = gnn_params or {}
    judge_kwargs = final_judge_params or {}
    output_kwargs = output_params or {}

    graph = StateGraph(PipelineState)
    graph.add_node("load_gnn", partial(load_gnn_node, **gnn_kwargs))
    graph.add_node("score", score_node)
    graph.add_node("pos_report", partial(pos_report_node, prompt_config=prompt_cfg))
    graph.add_node("neg_report", partial(neg_report_node, prompt_config=prompt_cfg))
    graph.add_node("attach_conf", attach_conf_node)
    graph.add_node("final_judge", partial(final_judge_node, prompt_config=prompt_cfg, **judge_kwargs))
    graph.add_node("format_output", partial(format_output_node, **output_kwargs))

    graph.set_entry_point("load_gnn")
    graph.add_edge("load_gnn", "score")
    graph.add_edge("score", "pos_report")
    graph.add_edge("score", "neg_report")
    graph.add_edge("pos_report", "attach_conf")
    graph.add_edge("neg_report", "attach_conf")
    graph.add_edge("attach_conf", "final_judge")
    graph.add_edge("final_judge", "format_output")
    graph.add_edge("format_output", END)

    return graph.compile()
