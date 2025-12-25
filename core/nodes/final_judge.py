import os
from typing import Dict, Optional

from core.prompts import PromptConfig, build_final_prompt


def final_judge_node(
    state: Dict,
    *,
    prompt_config: Optional[PromptConfig] = None,
    api_key_env: str = "DEEPSEEK_API_KEY",
    model: str = "deepseek-chat",
    base_url: Optional[str] = "https://api.deepseek.com",
    temperature: float = 0.2,
    system_prompt: Optional[str] = None,
):
    """LangGraph 节点：综合两份报告与置信度做最终决策。"""
    meta = state.get("meta", {})
    smiles = state.get("smiles")
    pos_report = state.get("pos_report")
    neg_report = state.get("neg_report")
    pos_conf = state.get("pos_conf")
    neg_conf = state.get("neg_conf")

    missing = [k for k, v in [("smiles", smiles), ("pos_report", pos_report), ("neg_report", neg_report), ("pos_conf", pos_conf), ("neg_conf", neg_conf)] if v is None]
    if missing:
        meta["final_judge_error"] = f"缺少字段: {', '.join(missing)}"
        return {"meta": meta}

    prompt_cfg = prompt_config or PromptConfig()
    final_prompt = build_final_prompt(
        smiles=smiles,
        pos_report=pos_report,
        neg_report=neg_report,
        pos_conf=float(pos_conf),
        neg_conf=float(neg_conf),
        prompt_config=prompt_cfg,
    )

    api_key = os.getenv(api_key_env)
    if not api_key:
        meta["final_judge_warning"] = f"未找到 API key 环境变量 {api_key_env}"
        return {"final_judgement": final_prompt, "meta": meta}

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": final_prompt})
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
        )
        content = resp.choices[0].message.content
        return {"final_judgement": content, "meta": meta}
    except Exception as exc:  # noqa: BLE001
        meta["final_judge_error"] = str(exc)
        return {"meta": meta}
