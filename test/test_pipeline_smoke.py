"""
简单流水线烟囱测试脚本：依赖 young-gnn + chemagent + openai/DeepSeek。
运行示例：
    python test/test_pipeline_smoke.py --smiles "CCO" --no-dump
"""

import argparse
import json
import os
import sys
from pathlib import Path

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


def main():
    parser = argparse.ArgumentParser(description="Run pipeline smoke test.")
    parser.add_argument("--smiles", type=str, default="FC(F)(F)COCCOCC(F)(F)F", help="测试 SMILES")
    parser.add_argument(
        "--ckpt",
        type=str,
        default="/Users/ayang/agent/predict/young-gnn/final_model/jcesr_5l_seed0_best.pth",
        help="GNN 权重路径",
    )
    parser.add_argument("--device", type=str, default=None, help="GNN 设备，例如 cpu 或 cuda:0")
    parser.add_argument("--final-model", type=str, default="deepseek-chat", help="最终判定模型")
    parser.add_argument("--final-base-url", type=str, default="https://api.deepseek.com", help="LLM Base URL")
    parser.add_argument("--api-key-env", type=str, default="DEEPSEEK_API_KEY", help="API Key 环境变量名")
    parser.add_argument("--output", type=str, default=None, help="输出路径")
    parser.add_argument("--no-dump", action="store_true", help="不写文件")
    args = parser.parse_args()

    app = build_app(
        prompt_config=PromptConfig(),
        gnn_params={"ckpt_path": args.ckpt, "device": args.device},
        final_judge_params={
            "model": args.final_model,
            "base_url": args.final_base_url,
            "api_key_env": args.api_key_env,
        },
        output_params={"output_path": args.output, "dump_json": not args.no_dump},
    )

    result = app.invoke(init_state(args.smiles))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
