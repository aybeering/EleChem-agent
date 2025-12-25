from dataclasses import dataclass


@dataclass
class PromptConfig:
    positive_template: str = (
        "请给出一个这个分子能作为电解液分子的分析报告，突出支持点并引用分子特征。SMILES: {smiles}"
    )
    negative_template: str = (
        "请给出一个这个分子不能作为电解液分子的分析报告，突出风险点和不利因素。SMILES: {smiles}"
    )
    final_template: str = (
        "你是一名电解液筛选专家。下面有两份报告和各自置信度，评估该分子是否能作为电解液分子。\n"
        "SMILES: {smiles}\n"
        "正向报告（置信度 {pos_conf:.2f}）:\n{pos_report}\n"
        "反向报告（置信度 {neg_conf:.2f}）:\n{neg_report}\n"
        "请综合两份报告与置信度，输出 JSON："
        '{{"decision": "yes|no|uncertain", "rationale": "简要理由", "final_confidence": 0-1之间的小数}}。'
    )


def build_positive_prompt(smiles: str, prompt_config: PromptConfig) -> str:
    return prompt_config.positive_template.format(smiles=smiles)


def build_negative_prompt(smiles: str, prompt_config: PromptConfig) -> str:
    return prompt_config.negative_template.format(smiles=smiles)


def build_final_prompt(
    smiles: str,
    pos_report: str,
    neg_report: str,
    pos_conf: float,
    neg_conf: float,
    prompt_config: PromptConfig,
) -> str:
    return prompt_config.final_template.format(
        smiles=smiles,
        pos_report=pos_report,
        neg_report=neg_report,
        pos_conf=pos_conf,
        neg_conf=neg_conf,
    )
