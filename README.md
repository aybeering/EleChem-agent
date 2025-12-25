# 电解液分子筛选预测系统

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

一个基于 GNN 模型和大语言模型的电解液分子筛选预测系统，结合图神经网络评分和专业的化学分析，对分子是否适合作为电解液进行综合评估。

## ✨ 主要特性

- 🧠 **GNN 初步评分**：使用图神经网络对分子进行快速评分
- 🔬 **专业化学分析**：基于 ChemAgent 的有机化学和物理化学分析
- 📊 **双视角评估**：生成正向（支持）和反向（风险）分析报告
- 🤖 **智能决策**：综合 GNN 评分和分析报告进行最终判断
- 🔄 **流水线架构**：基于 LangGraph 的可扩展流水线设计
- 📈 **置信度评估**：为每个分析提供置信度评分

## 📋 目录

- [快速开始](#快速开始)
- [安装](#安装)
- [使用方法](#使用方法)
- [项目结构](#项目结构)
- [核心模块](#核心模块)
- [示例](#示例)
- [配置说明](#配置说明)
- [开发指南](#开发指南)

## 🚀 快速开始

### 基本使用

```bash
# 激活 conda 环境
conda activate torch

# 运行测试脚本
python test/test_pipeline_smoke.py --smiles "CCO" --no-dump

# 或使用 CLI
python -m core.cli --smiles "CCO"
```

### Python API 使用

```python
from core.graph import build_app
from core.state import init_state
from core.prompts import PromptConfig

# 构建应用
app = build_app(
    prompt_config=PromptConfig(),
    gnn_params={"ckpt_path": "path/to/model.pth", "device": "cpu"},
    final_judge_params={
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
)

# 运行分析
result = app.invoke(init_state("CCO"))
print(result["final_output"])
```

## 📦 安装

### 环境要求

- Python 3.8+
- Conda（推荐使用 `torch` 环境）
- DeepSeek API 密钥（用于 LLM 分析）

### 安装步骤

1. **克隆仓库**

```bash
git clone <repository-url>
cd predict
```

2. **创建并激活 Conda 环境**

```bash
conda create -n torch python=3.8
conda activate torch
```

3. **安装依赖**

```bash
# 安装基础依赖
pip install langgraph openai python-dotenv rdkit

# 安装 GNN 相关依赖（如果使用 GPU）
pip install torch torch-geometric torch-scatter torch-sparse torch-cluster
```

4. **配置环境变量**

创建 `.env` 文件或在环境中设置：

```bash
export DEEPSEEK_API_KEY=your_api_key_here
```

5. **准备模型权重**

确保 GNN 模型权重文件位于：
```
young-gnn/final_model/jcesr_5l_seed0_best.pth
```

## 📖 使用方法

### 命令行接口

```bash
python -m core.cli --smiles "CCO" [选项]
```

**主要参数：**

- `--smiles`: 输入 SMILES 字符串（必需）
- `--ckpt`: GNN 模型权重路径（默认：`young-gnn/final_model/jcesr_5l_seed0_best.pth`）
- `--device`: 计算设备（`cpu` 或 `cuda:0`，默认自动检测）
- `--final-model`: LLM 模型名称（默认：`deepseek-chat`）
- `--final-base-url`: LLM API Base URL（默认：`https://api.deepseek.com`）
- `--api-key-env`: API Key 环境变量名（默认：`DEEPSEEK_API_KEY`）
- `--output`: 输出 JSON 文件路径
- `--no-dump`: 不写入文件，只打印结果

**示例：**

```bash
# 基本使用
python -m core.cli --smiles "CCO"

# 指定输出文件
python -m core.cli --smiles "CCO" --output results.json

# 使用 GPU
python -m core.cli --smiles "CCO" --device cuda:0

# 只打印结果，不保存
python -m core.cli --smiles "CCO" --no-dump
```

### 测试脚本

```bash
# 运行烟囱测试
python test/test_pipeline_smoke.py --smiles "CCO" --no-dump

# 使用自定义 SMILES
python test/test_pipeline_smoke.py --smiles "FC(F)(F)COCCOCC(F)(F)F"
```

## 📁 项目结构

```
predict/
├── README.md                    # 项目说明文档（本文件）
│
├── core/                        # 核心流水线模块
│   ├── __init__.py
│   ├── cli.py                   # 命令行接口
│   ├── graph.py                 # LangGraph 应用构建
│   ├── state.py                 # 流水线状态定义
│   ├── prompts.py               # 提示词配置
│   └── nodes/                   # 流水线节点
│       ├── load_gnn.py          # GNN 模型加载
│       ├── score.py              # GNN 评分
│       ├── pos_report.py         # 正向报告生成
│       ├── neg_report.py         # 反向报告生成
│       ├── attach_conf.py        # 置信度附加
│       ├── final_judge.py        # 最终决策
│       └── format_output.py      # 输出格式化
│
├── chemagent/                   # 化学分析代理模块
│   ├── README.md                # ChemAgent 详细文档
│   ├── chemagent.py             # 顶层 API
│   ├── str/                     # 结构化分析模块
│   │   ├── api_client.py        # API 客户端
│   │   ├── structure_parser.py # SMILES 解析
│   │   ├── organic_chem_analyzer.py  # 有机化学分析
│   │   └── phys_chem_analyzer.py     # 物理化学分析
│   └── skill/                   # 技能卡片库
│       ├── OrganicChem/         # 有机化学技能
│       └── PhysChem/            # 物理化学技能
│
├── young-gnn/                   # GNN 模型模块
│   ├── README.md                # GNN 模型文档
│   ├── model.py                 # 模型定义
│   ├── predict_smiles.py        # SMILES 预测接口
│   ├── final_model/             # 预训练模型权重
│   │   └── jcesr_5l_seed0_best.pth
│   └── requirements.txt         # GNN 依赖
│
├── test/                        # 测试模块
│   └── test_pipeline_smoke.py   # 烟囱测试脚本
│
└── data/                        # 数据目录
    └── output/                  # 输出结果
```

## 🔧 核心模块

### 1. 流水线架构（LangGraph）

系统使用 LangGraph 构建了一个多阶段的处理流水线：

```
load_gnn → score → pos_report ─┐
                └→ neg_report ─┴→ attach_conf → final_judge → format_output
```

**节点说明：**

- **load_gnn**: 加载 GNN 模型（支持缓存）
- **score**: 使用 GNN 对分子进行评分
- **pos_report**: 生成正向分析报告（支持作为电解液的理由）
- **neg_report**: 生成反向分析报告（不支持的理由和风险）
- **attach_conf**: 为报告附加置信度
- **final_judge**: 综合两份报告和置信度进行最终决策
- **format_output**: 格式化输出结果

### 2. GNN 评分模块

使用预训练的图神经网络（GIN）对分子进行快速评分：

- **模型架构**: 5 层 GIN，嵌入维度 300
- **输入**: SMILES 字符串
- **输出**: 0-1 之间的评分（越高表示越适合作为电解液）

### 3. ChemAgent 分析模块

基于大语言模型的化学分析系统：

- **OrganicChem**: 结构解剖、反应敏感位点识别、官能团簇路由
- **PhysChem**: 电子效应分析、HOMO/LUMO 分析、界面反应位点

详细文档请参考：`chemagent/README.md`

### 4. 最终决策模块

综合 GNN 评分和分析报告，输出结构化决策：

```json
{
  "decision": "yes|no|uncertain",
  "rationale": "简要理由",
  "final_confidence": 0.93
}
```

## 💡 示例

### 示例 1：基本分析

```python
from core.graph import build_app
from core.state import init_state
from core.prompts import PromptConfig

# 构建应用
app = build_app(
    prompt_config=PromptConfig(),
    gnn_params={
        "ckpt_path": "young-gnn/final_model/jcesr_5l_seed0_best.pth",
        "device": "cpu"
    },
    final_judge_params={
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
)

# 分析乙醇
result = app.invoke(init_state("CCO"))

# 查看结果
print(f"GNN 评分: {result['gnn_score']}")
print(f"正向置信度: {result['pos_conf']}")
print(f"反向置信度: {result['neg_conf']}")
print(f"最终决策: {result['final_judgement']}")
```

### 示例 2：批量分析

```python
from core.graph import build_app
from core.state import init_state
from core.prompts import PromptConfig

app = build_app(...)  # 同上

molecules = ["CCO", "CC(=O)O", "c1ccccc1"]

for smiles in molecules:
    result = app.invoke(init_state(smiles))
    decision = result.get("final_output", {}).get("final_judgement", "N/A")
    print(f"{smiles}: {decision}")
```

### 示例 3：自定义配置

```python
from core.graph import build_app
from core.state import init_state
from core.prompts import PromptConfig

# 自定义提示词
custom_prompt = PromptConfig(
    positive_template="分析该分子作为电解液的优点。SMILES: {smiles}",
    negative_template="分析该分子作为电解液的缺点。SMILES: {smiles}",
)

app = build_app(
    prompt_config=custom_prompt,
    gnn_params={"ckpt_path": "path/to/model.pth"},
    final_judge_params={
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
)
```

## ⚙️ 配置说明

### 环境变量

- `DEEPSEEK_API_KEY`: DeepSeek API 密钥（必需）

### 模型配置

GNN 模型参数（在 `load_gnn_node` 中配置）：

- `num_layer`: 图神经网络层数（默认：5）
- `emb_dim`: 嵌入维度（默认：300）
- `graph_pooling`: 图池化方式（默认：`mean`）
- `gnn_type`: GNN 类型（默认：`gin`）

### LLM 配置

最终决策模块参数：

- `model`: 模型名称（默认：`deepseek-chat`）
- `base_url`: API Base URL（默认：`https://api.deepseek.com`）
- `temperature`: 生成温度（默认：0.2）
- `api_key_env`: API Key 环境变量名（默认：`DEEPSEEK_API_KEY`）

## 🛠️ 开发指南

### 运行测试

```bash
# 烟囱测试
python test/test_pipeline_smoke.py --smiles "CCO" --no-dump

# 网络检查
python test/check_network.py
```

### 添加新节点

1. 在 `core/nodes/` 目录下创建新节点文件
2. 实现节点函数，接受 `state` 字典并返回更新后的状态
3. 在 `core/graph.py` 中注册新节点

### 扩展分析模块

参考 `chemagent/` 模块的结构，可以添加新的分析器：

1. 在 `chemagent/str/` 下创建新的分析器
2. 在 `core/nodes/` 中创建对应的节点
3. 在 `core/graph.py` 中集成到流水线

## ⚠️ 注意事项

1. **API 密钥**：需要配置 DeepSeek API 密钥才能使用 LLM 分析功能
2. **模型权重**：确保 GNN 模型权重文件存在且路径正确
3. **OpenMP 冲突**：如果遇到 OpenMP 库冲突，设置环境变量：
   ```bash
   export KMP_DUPLICATE_LIB_OK=TRUE
   ```
4. **计算资源**：GNN 推理可以在 CPU 或 GPU 上运行，LLM 调用需要网络连接
5. **成本控制**：注意 API 调用次数和 token 消耗

## 📊 输出格式

系统输出包含以下字段：

```json
{
  "smiles": "CCO",
  "gnn_score": 0.93,
  "pos_report": "正向分析报告...",
  "neg_report": "反向分析报告...",
  "pos_conf": 0.93,
  "neg_conf": 0.07,
  "final_judgement": "{\"decision\": \"no\", \"rationale\": \"...\", \"final_confidence\": 0.93}",
  "meta": {
    "gnn_device": "cpu",
    "gnn_ckpt": "path/to/model.pth"
  },
  "final_output": { ... }
}
```

## 🤝 贡献

欢迎贡献代码、报告问题或提出建议！

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

## 📄 许可证

本项目采用 MIT 许可证。

## 🙏 致谢

- [LangGraph](https://github.com/langchain-ai/langgraph) - 流水线框架
- [RDKit](https://www.rdkit.org/) - 化学信息学工具包
- [DeepSeek](https://www.deepseek.com/) - 大语言模型 API
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/) - 图神经网络库

## 📧 联系方式

如有问题或建议，请通过以下方式联系：

- 提交 Issue
- 发送 Pull Request

---

**电解液分子筛选预测系统** - 结合 GNN 和 LLM 的智能分子评估 🧪🤖

