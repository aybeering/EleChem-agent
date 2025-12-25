import argparse
import json

from core.graph import build_app
from core.prompts import PromptConfig
from core.state import init_state


def main():
    parser = argparse.ArgumentParser(description="Run the electrolyte screening pipeline.")
    parser.add_argument("--smiles", type=str, required=True, help="输入 SMILES 字符串")
    parser.add_argument(
        "--ckpt",
        type=str,
        default="/Users/ayang/agent/predict/young-gnn/final_model/jcesr_5l_seed0_best.pth",
        help="young-gnn 模型权重路径",
    )
    parser.add_argument("--device", type=str, default=None, help="GNN 设备，例如 cpu 或 cuda:0")
    parser.add_argument("--final-model", type=str, default="deepseek-chat", help="最终判定使用的 LLM 模型名")
    parser.add_argument("--final-base-url", type=str, default="https://api.deepseek.com", help="LLM Base URL，可指向 DeepSeek 等")
    parser.add_argument("--api-key-env", type=str, default="DEEPSEEK_API_KEY", help="读取 API Key 的环境变量名")
    parser.add_argument("--output", type=str, default=None, help="输出 JSON 路径，默认写入 data/output/<smiles>.json")
    parser.add_argument("--no-dump", action="store_true", help="不写入文件，只打印结果")
    args = parser.parse_args()

    prompt_cfg = PromptConfig()
    gnn_params = {"ckpt_path": args.ckpt, "device": args.device}
    judge_params = {
        "model": args.final_model,
        "base_url": args.final_base_url,
        "api_key_env": args.api_key_env,
    }
    output_params = {"output_path": args.output, "dump_json": not args.no_dump}

    app = build_app(
        prompt_config=prompt_cfg,
        gnn_params=gnn_params,
        final_judge_params=judge_params,
        output_params=output_params,
    )

    result = app.invoke(init_state(args.smiles))
    final_output = result.get("final_output") or result
    print(json.dumps(final_output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
