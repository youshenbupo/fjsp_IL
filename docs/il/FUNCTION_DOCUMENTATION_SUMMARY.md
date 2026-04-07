# 函数输入输出注释汇总文档

## 说明

本文档汇总了项目中已添加详细输入输出注释的文件。每个注释包含：
- **输入格式**：参数的类型、形状、示例值
- **输出格式**：返回值的类型、形状、示例值
- **实际例子**：具体的输入输出示例

---

## 已注释文件列表

### 1. 核心模块 (IL/core/)

| 文件名 | 主要类/函数 | 注释内容 |
|--------|-------------|----------|
| `edge_aware_gnn_annotated.py` | `EdgeAwareGATLayer` | forward(), _softmax_by_src() |
| | `EdgeAwareHeterogeneousGNN` | __init__(), forward() |
| | `EdgeFeatureExtractor` | extract_machine_compat_edges() |
| `pointer_network_3stage_annotated.py` | `BilinearPointer` | forward() |
| | `ThreeStagePointer` | __init__(), forward(), select_actions() |
| | `SlotFeatureExtractor` | __init__(), extract_slots(), _find_op_node() |
| `rescheduling_env_annotated.py` | `InsertionAction` | 数据类字段 |
| | `ReschedulingState` | 数据类字段 |
| | `ReschedulingEnv` | __init__(), step_insert(), _compute_insert_start_time(), _find_insert_position(), _right_shift_conflicting_ops(), _cascade_propagate(), _cascade_job_ops(), _update_machine_schedule(), _update_makespan(), _compute_reward(), get_state(), get_machine_schedule() |
| `rescheduling_graph_builder_annotated.py` | `ReschedulingOperationNode` | 数据类字段 |
| | `ReschedulingGraphBuilder` | __init__(), build_rescheduling_graph(), _get_op_idx_in_job(), _build_rescheduling_features() |
| | (模块函数) | build_rescheduling_graph_from_snapshot(), _build_simplified_graph() |
| `shapley_reward_annotated.py` | `ShapleyRewardCalculator` | 所有方法 |
| `submodular_selection_annotated.py` | `SubmodularDataSelector` | 所有方法 |
| `unified_model_annotated.py` | `UnifiedFJSPModel` | 主要方法 |

### 2. 数据模块 (IL/data/)

| 文件名 | 主要类/函数 | 注释内容 |
|--------|-------------|----------|
| `dynamic_collect_v2_annotated.py` | `NewJob` | 数据类字段 |
| | `TimeSlot` | 数据类字段 |
| | `PoissonJobGenerator` | __init__(), generate_arrival_times(), generate_job(), generate_job_sequence() |
| | `GanttChart` | __init__(), add_operation(), get_machine_slots(), find_idle_time_window(), get_operation(), get_machine_schedule() |

---

## 注释格式示例

### 函数注释模板

```python
def function_name(self, param1: type1, param2: type2) -> return_type:
    """
    函数描述
    
    Args:
        param1 (type1): 参数1描述
            形状: [shape]
            示例: value
            含义: description
            
        param2 (type2): 参数2描述
            形状: [shape]
            示例: value
            含义: description
            
    Returns:
        result (return_type): 返回值描述
            形状: [shape]
            示例: value
            含义: description
            
    完整示例:
        >>> result = function_name(param1=value1, param2=value2)
        >>> print(result)
    """
```

---

## 核心类注释详情

### 1. EdgeAwareGATLayer.forward()

**输入:**
- `x`: 节点特征 `[num_nodes, node_dim]`，示例: `torch.randn(10, 64)`
- `edge_index`: 边索引 `[2, num_edges]`，示例: `torch.tensor([[0, 1, 2], [1, 2, 3]])`
- `edge_attr`: 边特征 `[num_edges, edge_dim]`，示例: `torch.tensor([[5.0], [3.0], [7.0]])`

**输出:**
- `out`: 更新后的节点特征 `[num_nodes, node_dim]`，示例: `torch.randn(10, 64)`

---

### 2. ThreeStagePointer.forward()

**输入:**
- `graph_data`: 图数据字典，包含`op_features`和`machine_features`
- `new_op_mask`: 新工序掩码 `[num_ops]`，示例: `torch.tensor([0, 0, 1, 0, 1])`
- `machine_mask`: 机器掩码 `[num_machines]`，示例: `torch.tensor([1, 0, 1])`
- `slot_candidates`: 插槽候选 `[num_slots, slot_feature_dim]`

**输出:**
- `op_logits`: 工序选择分数 `[num_ops]`
- `machine_logits`: 机器选择分数 `[num_machines]`
- `slot_logits`: 插槽选择分数 `[num_slots]`

---

### 3. ReschedulingEnv.step_insert()

**输入:**
- `new_op_job_id`: 工件ID，示例: `5`
- `new_op_idx`: 工序索引，示例: `0`
- `machine_id`: 机器ID，示例: `2`
- `insert_after`: 插入位置，示例: `(3, 1)` 或 `None`
- `proc_time`: 加工时间，示例: `5.0`
- `ready_time`: 就绪时间，示例: `10.0`

**输出:**
- `reward`: 奖励值，示例: `-15.5`
- `done`: 是否完成，示例: `True`
- `info`: 额外信息字典，包含`new_makespan`, `makespan_bound`, `shift_amount`等

---

### 4. ReschedulingGraphBuilder.build_rescheduling_graph()

**输入:**
- `env_state`: 环境状态字典，示例: `{'job_num': 10, 'machine_num': 5, ...}`
- `parm_mk`: FJSP参数，示例: `[5, {...}, ...]`
- `old_schedule`: 旧调度方案，示例: `{0: [(0, 0.0, 5.0), ...], ...}`
- `new_job_ids`: 新工件ID列表，示例: `[5, 6]`

**输出:**
- `graph_data`: 图数据字典，包含:
  - `num_op_nodes`: 工序节点数
  - `num_machine_nodes`: 机器节点数
  - `op_features`: 工序特征 `[num_ops, feature_dim]`
  - `machine_features`: 机器特征
  - 各种边索引

---

### 5. PoissonJobGenerator.generate_job_sequence()

**输入:**
- `max_time`: 最大仿真时间，示例: `1000.0`
- `n_machines`: 机器数量，示例: `5`

**输出:**
- `jobs`: 新工件列表，示例: `[NewJob(job_id=1, ...), NewJob(job_id=2, ...), ...]`

---

### 6. GanttChart.find_idle_time_window()

**输入:**
- `machine_id`: 机器ID，示例: `2`
- `proc_time`: 所需加工时间，示例: `5.0`
- `ready_time`: 就绪时间，示例: `50.0`

**输出:**
- `start_time`: 找到的开始时间，示例: `60.0`，返回`None`表示未找到

---

## 使用说明

1. **查看完整注释**：打开对应的`*_annotated.py`文件
2. **搜索函数**：使用编辑器的搜索功能查找特定函数
3. **理解格式**：每个参数和返回值都有详细的格式说明和示例

---

## 文件位置

所有带注释的文件都位于原文件同级目录，文件名后缀为`_annotated.py`：

```
IL/
├── core/
│   ├── edge_aware_gnn_annotated.py
│   ├── pointer_network_3stage_annotated.py
│   ├── rescheduling_env_annotated.py
│   ├── rescheduling_graph_builder_annotated.py
│   ├── shapley_reward_annotated.py
│   ├── submodular_selection_annotated.py
│   └── unified_model_annotated.py
├── data/
│   └── dynamic_collect_v2_annotated.py
```

---

**文档版本**: 1.0  
**最后更新**: 2026-04-02
