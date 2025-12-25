from pathlib import Path
from typing import Dict, Optional
import sys

from core.prompts import PromptConfig, build_negative_prompt


def _ensure_sys_path():
    repo_root = Path(__file__).resolve().parents[2]
    chem_dir = repo_root / "chemagent"
    if str(repo_root) not in sys.path:
        sys.path.append(str(repo_root))
    if str(chem_dir) not in sys.path:
        sys.path.append(str(chem_dir))


def _format_report(prompt_text: str, result) -> str:
    organic = result.organic_chem or ""
    phys = result.phys_chem or ""
    return "\n".join(
        [
            prompt_text,
            "",
            "[OrganicChem]",
            organic,
            "",
            "[PhysChem]",
            phys,
        ]
    )


def neg_report_node(
    state: Dict,
    *,
    prompt_config: Optional[PromptConfig] = None,
    run_organic: bool = True,
    run_physchem: bool = True,
):
    """LangGraph 节点：生成反向（不支持）报告。"""
    meta = state.get("meta", {})
    smiles = state.get("smiles")
    if not smiles:
        meta["neg_report_error"] = "缺少 smiles"
        return {"meta": meta}

    try:
        _ensure_sys_path()
        from chemagent.chemagent import Chem
    except Exception as exc:  # noqa: BLE001
        meta["neg_report_error"] = f"导入 chemagent 失败: {exc}"
        return {"meta": meta}

    prompt_cfg = prompt_config or PromptConfig()
    prompt_text = build_negative_prompt(smiles, prompt_cfg)

    try:
        result = Chem.smi(smiles, run_organic=run_organic, run_physchem=run_physchem)
        report = _format_report(prompt_text, result)
        return {"neg_report": report, "meta": meta}
    except Exception as exc:  # noqa: BLE001
        meta["neg_report_error"] = f"ChemAgent 报告失败: {exc}"
        return {"meta": meta}
