import operator
from typing import Any, Dict, TypedDict
from typing_extensions import Annotated


class PipelineState(TypedDict, total=False):
    smiles: str
    gnn_score: float
    pos_report: str
    neg_report: str
    pos_conf: float
    neg_conf: float
    final_judgement: str
    meta: Annotated[Dict[str, Any], operator.or_]
    final_output: Dict[str, Any]


def init_state(smiles: str) -> PipelineState:
    """Create an initial pipeline state."""
    return {"smiles": smiles, "meta": {}}
