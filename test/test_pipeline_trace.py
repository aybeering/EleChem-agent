"""
流水线追踪测试脚本：记录并保存每个流程节点的处理逻辑和结果。
运行示例：
    python test/test_pipeline_trace.py --smiles "CCO" --output-dir test_outputs
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

# 自动处理 OpenMP 库冲突问题（macOS 常见问题）
# 如果多个库都链接了 OpenMP，会出现冲突，设置此环境变量可以避免崩溃
if "KMP_DUPLICATE_LIB_OK" not in os.environ:
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 确保可以从仓库根目录导入 core 包
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from core.graph import build_app
from core.prompts import PromptConfig
from core.state import init_state


def _slugify(smiles: str) -> str:
    """将 SMILES 转换为安全的文件名"""
    safe = "".join(ch if ch.isalnum() else "_" for ch in smiles)
    return safe or "molecule"


def _truncate_text(text: str, max_length: int = 500) -> str:
    """截断长文本，用于显示"""
    if not text:
        return ""
    if len(text) <= max_length:
        return text
    return text[:max_length] + f"... (截断，总长度: {len(text)})"


def _save_node_state(
    node_name: str,
    state_before: Dict[str, Any],
    state_after: Dict[str, Any],
    output_dir: Path,
    step: int,
):
    """保存单个节点的状态信息"""
    node_output = {
        "node_name": node_name,
        "step": step,
        "timestamp": datetime.now().isoformat(),
        "state_before": {
            k: v for k, v in state_before.items() if k != "meta"
        },
        "state_after": {
            k: v for k, v in state_after.items() if k != "meta"
        },
        "meta": state_after.get("meta", {}),
        "changes": {
            k: v
            for k, v in state_after.items()
            if k not in state_before or state_before[k] != v
        },
    }

    # 对于长文本字段，添加摘要到 JSON
    for key in ["pos_report", "neg_report", "final_judgement"]:
        if key in node_output["state_after"]:
            value = node_output["state_after"][key]
            if isinstance(value, str) and len(value) > 100:
                node_output[f"{key}_summary"] = _truncate_text(value, 200)

    # 保存节点状态到 JSON 文件
    node_file = output_dir / f"step_{step:02d}_{node_name}.json"
    with open(node_file, "w", encoding="utf-8") as f:
        json.dump(node_output, f, ensure_ascii=False, indent=2)

    # 对于包含长文本的节点，单独保存文本内容
    text_fields = ["pos_report", "neg_report", "final_judgement"]
    for field in text_fields:
        if field in state_after and isinstance(state_after[field], str):
            text_file = output_dir / f"step_{step:02d}_{node_name}_{field}.txt"
            with open(text_file, "w", encoding="utf-8") as f:
                f.write(state_after[field])

    # 打印节点执行信息
    print(f"\n{'='*60}")
    print(f"步骤 {step}: {node_name}")
    print(f"{'='*60}")
    
    if "changes" in node_output and node_output["changes"]:
        print("状态变化:")
        for key, value in node_output["changes"].items():
            if key == "meta":
                continue
            if isinstance(value, str) and len(value) > 100:
                print(f"  {key}: {_truncate_text(value, 100)}")
            else:
                print(f"  {key}: {value}")
    
    if "meta" in node_output and node_output["meta"]:
        errors = {k: v for k, v in node_output["meta"].items() if "error" in k.lower()}
        if errors:
            print("错误信息:")
            for key, value in errors.items():
                print(f"  {key}: {value}")
    
    print(f"状态已保存到: {node_file}")
    
    # 提示长文本文件
    text_fields = ["pos_report", "neg_report", "final_judgement"]
    for field in text_fields:
        if field in state_after and isinstance(state_after[field], str) and len(state_after[field]) > 100:
            text_file = output_dir / f"step_{step:02d}_{node_name}_{field}.txt"
            print(f"  长文本已保存到: {text_file}")


def main():
    parser = argparse.ArgumentParser(
        description="运行流水线追踪测试，记录每个节点的处理逻辑"
    )
    parser.add_argument(
        "--smiles",
        type=str,
        default="CCO",
        help="测试 SMILES",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="/Users/ayang/agent/predict/young-gnn/final_model/jcesr_5l_seed0_best.pth",
        help="GNN 权重路径",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="GNN 设备，例如 cpu 或 cuda:0",
    )
    parser.add_argument(
        "--final-model",
        type=str,
        default="deepseek-chat",
        help="最终判定模型",
    )
    parser.add_argument(
        "--final-base-url",
        type=str,
        default="https://api.deepseek.com",
        help="LLM Base URL",
    )
    parser.add_argument(
        "--api-key-env",
        type=str,
        default="DEEPSEEK_API_KEY",
        help="API Key 环境变量名",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="输出目录，默认: test_outputs/<smiles>_<timestamp>",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="不保存文件，只打印",
    )
    args = parser.parse_args()

    # 创建输出目录
    if args.no_save:
        output_dir = None
    else:
        if args.output_dir:
            output_dir = Path(args.output_dir)
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_smiles = _slugify(args.smiles)
            output_dir = Path("test_outputs") / f"{safe_smiles}_{timestamp}"
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"输出目录: {output_dir}")

    # 构建应用
    app = build_app(
        prompt_config=PromptConfig(),
        gnn_params={"ckpt_path": args.ckpt, "device": args.device},
        final_judge_params={
            "model": args.final_model,
            "base_url": args.final_base_url,
            "api_key_env": args.api_key_env,
        },
        output_params={"output_path": None, "dump_json": False},  # 我们自己保存
    )

    # 初始化状态
    initial_state = init_state(args.smiles)
    print(f"\n开始执行流水线，SMILES: {args.smiles}")
    print(f"初始状态: {json.dumps(initial_state, ensure_ascii=False, indent=2)}")

    # 使用 stream 逐步执行并记录每个节点
    current_state = initial_state.copy()
    step = 0

    # 定义节点执行顺序（根据 graph.py 中的边定义）
    node_order = [
        "load_gnn",
        "score",
        ("pos_report", "neg_report"),  # 并行节点
        "attach_conf",
        "final_judge",
        "format_output",
    ]

    try:
        # 使用 stream 获取每个节点的输出
        # LangGraph stream 返回格式: [{"node_name": {"key": "value"}}, ...]
        for event in app.stream(initial_state):
            # event 是一个字典，键是节点名，值是节点输出的状态更新
            for node_name, node_output in event.items():
                step += 1
                
                # 保存节点状态
                state_before = current_state.copy()
                
                # 更新状态（node_output 是节点返回的状态更新字典）
                if isinstance(node_output, dict):
                    current_state.update(node_output)
                else:
                    # 如果不是字典，尝试转换
                    current_state.update({"node_output": node_output})
                
                state_after = current_state.copy()

                if output_dir:
                    _save_node_state(
                        node_name,
                        state_before,
                        state_after,
                        output_dir,
                        step,
                    )
                else:
                    # 只打印，不保存
                    print(f"\n步骤 {step}: {node_name}")
                    changes = {
                        k: v
                        for k, v in state_after.items()
                        if k not in state_before or state_before[k] != v
                    }
                    if changes:
                        print("状态变化:")
                        for key, value in changes.items():
                            if key == "meta":
                                # 只显示 meta 中的错误
                                if isinstance(value, dict):
                                    errors = {k: v for k, v in value.items() if "error" in k.lower()}
                                    if errors:
                                        print("  meta (错误):")
                                        for k, v in errors.items():
                                            print(f"    {k}: {v}")
                                continue
                            if isinstance(value, str) and len(value) > 200:
                                print(f"  {key}: {_truncate_text(value, 200)}")
                            elif isinstance(value, dict):
                                print(f"  {key}: <dict with {len(value)} keys>")
                            else:
                                print(f"  {key}: {value}")

        # 保存最终完整状态
        if output_dir:
            final_file = output_dir / "final_state.json"
            with open(final_file, "w", encoding="utf-8") as f:
                json.dump(current_state, f, ensure_ascii=False, indent=2)
            print(f"\n最终状态已保存到: {final_file}")

            # 创建执行摘要
            summary = {
                "smiles": args.smiles,
                "timestamp": datetime.now().isoformat(),
                "total_steps": step,
                "final_gnn_score": current_state.get("gnn_score"),
                "final_pos_conf": current_state.get("pos_conf"),
                "final_neg_conf": current_state.get("neg_conf"),
                "final_judgement": current_state.get("final_judgement"),
                "output_dir": str(output_dir),
                "errors": {
                    k: v
                    for k, v in current_state.get("meta", {}).items()
                    if "error" in k.lower()
                },
            }
            summary_file = output_dir / "summary.json"
            with open(summary_file, "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            print(f"执行摘要已保存到: {summary_file}")

        # 打印最终结果
        print(f"\n{'='*60}")
        print("最终结果")
        print(f"{'='*60}")
        print(f"GNN 评分: {current_state.get('gnn_score')}")
        print(f"正向置信度: {current_state.get('pos_conf')}")
        print(f"反向置信度: {current_state.get('neg_conf')}")
        if current_state.get("final_judgement"):
            print(f"最终决策: {current_state.get('final_judgement')}")

    except Exception as e:
        print(f"\n错误: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        
        # 保存错误状态
        if output_dir:
            error_file = output_dir / "error_state.json"
            with open(error_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "error": str(e),
                        "traceback": traceback.format_exc(),
                        "state": current_state,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            print(f"错误状态已保存到: {error_file}")
        sys.exit(1)


if __name__ == "__main__":
    main()

