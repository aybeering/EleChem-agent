# 流水线追踪测试说明

`test_pipeline_trace.py` 是一个用于追踪和记录流水线每个节点处理逻辑的测试脚本。

## 功能特性

- ✅ **记录每个节点的状态变化**：保存每个节点执行前后的完整状态
- ✅ **保存中间结果**：每个节点的输出都保存为独立的 JSON 文件
- ✅ **长文本单独保存**：报告等长文本内容单独保存为 .txt 文件
- ✅ **执行摘要**：生成包含关键信息的摘要文件
- ✅ **错误追踪**：如果执行失败，保存错误状态和堆栈信息

## 使用方法

### 基本使用

```bash
# 使用默认 SMILES (CCO)
python test/test_pipeline_trace.py

# 指定 SMILES
python test/test_pipeline_trace.py --smiles "CCO"

# 指定输出目录
python test/test_pipeline_trace.py --smiles "CCO" --output-dir my_outputs
```

### 完整参数示例

```bash
python test/test_pipeline_trace.py \
    --smiles "CCO" \
    --ckpt "path/to/model.pth" \
    --device "cpu" \
    --final-model "deepseek-chat" \
    --final-base-url "https://api.deepseek.com" \
    --api-key-env "DEEPSEEK_API_KEY" \
    --output-dir "test_outputs"
```

### 只打印不保存

```bash
python test/test_pipeline_trace.py --smiles "CCO" --no-save
```

## 输出文件结构

执行后会生成以下文件结构：

```
test_outputs/
├── CCO_20250101_120000/          # 输出目录（SMILES_时间戳）
│   ├── step_01_load_gnn.json     # 节点1：加载GNN模型
│   ├── step_02_score.json        # 节点2：GNN评分
│   ├── step_03_pos_report.json   # 节点3：正向报告
│   ├── step_03_pos_report_pos_report.txt  # 正向报告完整文本
│   ├── step_04_neg_report.json   # 节点4：反向报告
│   ├── step_04_neg_report_neg_report.txt  # 反向报告完整文本
│   ├── step_05_attach_conf.json  # 节点5：附加置信度
│   ├── step_06_final_judge.json  # 节点6：最终决策
│   ├── step_06_final_judge_final_judgement.txt  # 最终决策完整文本
│   ├── step_07_format_output.json  # 节点7：格式化输出
│   ├── final_state.json          # 最终完整状态
│   └── summary.json              # 执行摘要
```

## 文件格式说明

### 节点状态文件 (step_XX_node.json)

每个节点状态文件包含：

```json
{
  "node_name": "score",
  "step": 2,
  "timestamp": "2025-01-01T12:00:00",
  "state_before": {
    "smiles": "CCO",
    "meta": {}
  },
  "state_after": {
    "smiles": "CCO",
    "gnn_score": 0.93,
    "meta": {}
  },
  "meta": {
    "gnn_device": "cpu",
    "gnn_ckpt": "path/to/model.pth"
  },
  "changes": {
    "gnn_score": 0.93
  }
}
```

### 摘要文件 (summary.json)

```json
{
  "smiles": "CCO",
  "timestamp": "2025-01-01T12:00:00",
  "total_steps": 7,
  "final_gnn_score": 0.93,
  "final_pos_conf": 0.93,
  "final_neg_conf": 0.07,
  "final_judgement": "{\"decision\": \"no\", ...}",
  "output_dir": "test_outputs/CCO_20250101_120000",
  "errors": {}
}
```

## 节点执行顺序

1. **load_gnn**: 加载 GNN 模型
2. **score**: 使用 GNN 对分子评分
3. **pos_report**: 生成正向报告（并行）
4. **neg_report**: 生成反向报告（并行）
5. **attach_conf**: 根据评分计算置信度
6. **final_judge**: 综合报告进行最终决策
7. **format_output**: 格式化并整理输出

## 调试技巧

1. **查看节点状态变化**：检查 `changes` 字段了解节点做了什么
2. **查看错误信息**：检查 `meta` 字段中的 `*_error` 键
3. **查看完整报告**：长文本保存在对应的 `.txt` 文件中
4. **对比节点输出**：使用 `state_before` 和 `state_after` 对比

## 注意事项

- 确保已配置 `DEEPSEEK_API_KEY` 环境变量
- GNN 模型权重文件路径需正确
- 如果遇到 OpenMP 冲突，设置 `KMP_DUPLICATE_LIB_OK=TRUE`
- 长文本报告会同时保存在 JSON（摘要）和 TXT（完整）文件中

## 与普通测试的区别

| 特性 | test_pipeline_smoke.py | test_pipeline_trace.py |
|------|------------------------|------------------------|
| 输出 | 最终结果 | 每个节点的中间状态 |
| 文件保存 | 单个 JSON | 多个 JSON + TXT |
| 调试信息 | 基础 | 详细 |
| 执行时间 | 较快 | 稍慢（需要保存文件）|
| 用途 | 快速验证 | 深度调试和分析 |

