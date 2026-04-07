# 动态重调度数据验证报告

## 验证结果: ✅ 成功

生成的 `.pkl` 文件包含完整的快照特征，可用于GNN训练。

## 文件信息

- **文件路径**: `IL/data/test_dynamic_output.pkl`
- **文件大小**: 162,729 bytes (158.9 KB)
- **样本数量**: 112 个数据点
- **生成时间**: 2026-04-02T22:54:47

## 数据结构

### 顶层结构
```python
{
    'data': [...],           # 112个样本
    'n_machines': 6,         # 机器数量
    'lambda_rate': 0.5,      # 泊松到达率
    'timestamp': '2026-04-02T22:54:47...'
}
```

### 样本结构
每个样本包含：
```python
{
    'state_snapshot': {...},    # 车间状态快照
    'new_job': NewJob,          # 新工件信息
    'action_label': {...},      # ITW-ECT决策
    'arrival_time': float       # 到达时间
}
```

### State Snapshot 详情
```python
{
    'current_time': float,              # 当前时间
    'frozen_time': float,               # 冻结时间
    'machine_schedules': [...],         # 机器调度
    'n_machines': int,                  # 机器数
    'gnn_features': {...}               # GNN特征
}
```

### GNN Features 详情
```python
{
    'op_features': Tensor[40, 6],           # 工序节点特征
    'machine_features': Tensor[6, 4],       # 机器节点特征
    'edge_index_precedence': Tensor[2, 30], # 先后关系边
    'num_op_nodes': 40,                      # 工序节点数
    'num_machine_nodes': 6,                  # 机器节点数
    'op_node_info': [...]                    # 节点详细信息
}
```

## 特征维度说明

### 工序节点特征 (6维)
1. `job_id / 100.0` - 归一化工件ID
2. `op_idx / 10.0` - 工序索引
3. `start_time / 1000.0` - 开始时间
4. `end_time / 1000.0` - 结束时间
5. `is_frozen` - 是否冻结 (0或1)
6. `machine_id / n_machines` - 机器ID

### 机器节点特征 (4维)
1. `machine_id / n_machines` - 机器ID
2. `total_busy_time / 1000.0` - 总负载
3. `next_available / 1000.0` - 下次可用时间
4. `n_ops / 100.0` - 工序数量

## 统计数据

| 指标 | 值 |
|-----|---|
| 到达时间范围 | [0.94, 198.14] |
| 平均到达间隔 | 1.78 (理论: 2.00) |
| 平均makespan | 450.43 |
| makespan范围 | [28.98, 846.21] |
| 总调度工序数 | 440 (最后样本) |

## 数据质量检查

- ✅ 所有样本包含必需的4个键
- ✅ 所有makespan有效 (无NaN/Inf)
- ✅ 所有机器ID在有效范围内 [0, 5]
- ✅ GNN特征维度正确
- ✅ 边索引格式正确

## 使用示例

```python
import pickle
import torch

# 加载数据
with open('test_dynamic_output.pkl', 'rb') as f:
    data = pickle.load(f)

# 获取第一个样本
sample = data['data'][0]

# 提取GNN特征
gnn_features = sample['state_snapshot']['gnn_features']
op_features = gnn_features['op_features']  # [N, 6]
machine_features = gnn_features['machine_features']  # [M, 4]
edge_index = gnn_features['edge_index_precedence']  # [2, E]

# 用于训练
# 输入: (op_features, machine_features, edge_index)
# 输出: sample['action_label']['selected_machine']
```

## 结论

✅ **成功生成带有完整快照特征的 .pkl 文件**

数据包含：
1. 泊松过程生成的紧急订单
2. ITW-ECT启发式决策标签
3. 完整的GNN图特征
4. 可用于3-Stage Pointer Network训练

数据可直接用于训练动态重调度模型！
