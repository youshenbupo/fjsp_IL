# FJSP 模仿学习项目完整文档

## 目录
1. [项目概述](#1-项目概述)
2. [核心概念与数学基础](#2-核心概念与数学基础)
3. [数据收集模块](#3-数据收集模块)
4. [模型架构](#4-模型架构)
5. [训练流程](#5-训练流程)
6. [测试与评估](#6-测试与评估)
7. [重调度系统](#7-重调度系统)
8. [代码结构详解](#8-代码结构详解)
9. [使用指南](#9-使用指南)
10. [故障排查](#10-故障排查)

---

## 1. 项目概述

### 1.1 问题定义

**柔性作业车间调度问题 (Flexible Job Shop Scheduling Problem, FJSP)**

FJSP是经典JSP的扩展，每个工序可以在多台兼容机器上加工，每台机器有不同的加工时间。

**数学定义：**

给定：
- $n$ 个工件 $J = \{J_1, J_2, ..., J_n\}$
- $m$ 台机器 $M = \{M_1, M_2, ..., M_m\}$
- 每个工件 $J_i$ 有 $n_i$ 道工序 $O_{i,1}, O_{i,2}, ..., O_{i,n_i}$
- 每道工序 $O_{i,j}$ 有兼容机器集合 $\mathcal{M}_{i,j} \subseteq M$
- 加工时间 $p_{i,j,k}$ 表示工序 $O_{i,j}$ 在机器 $M_k$ 上的加工时间

**决策变量：**
- $x_{i,j,k} \in \{0,1\}$：工序 $O_{i,j}$ 是否在机器 $M_k$ 上加工
- $s_{i,j} \geq 0$：工序 $O_{i,j}$ 的开始时间
- $C_{max}$：makespan（最大完工时间）

**目标：**
$$\min C_{max} = \max_{i,j} (s_{i,j} + \sum_{k} p_{i,j,k} \cdot x_{i,j,k})$$

**约束条件：**

1. **工序顺序约束（Precedence）：**
   $$s_{i,j+1} \geq s_{i,j} + \sum_{k} p_{i,j,k} \cdot x_{i,j,k}, \quad \forall i, j$$

2. **机器独占约束（Machine Capacity）：**
   $$\text{如果 } x_{i,j,k} = x_{i',j',k} = 1 \text{ 且 } (i,j) \neq (i',j')$$
   $$\text{则 } s_{i,j} \geq s_{i',j'} + p_{i',j',k} \text{ 或 } s_{i',j'} \geq s_{i,j} + p_{i,j,k}$$

3. **机器兼容性约束：**
   $$x_{i,j,k} = 0, \quad \forall k \notin \mathcal{M}_{i,j}$$

4. **单机器选择约束：**
   $$\sum_{k \in \mathcal{M}_{i,j}} x_{i,j,k} = 1, \quad \forall i, j$$

---

### 1.2 项目架构

```
FJSP-Imitation-Learning/
├── IL/                          # 主代码目录
│   ├── core/                    # 核心模块
│   │   ├── unified_model_v2.py      # 统一模型V2
│   │   ├── edge_aware_gnn.py        # 边感知GNN
│   │   ├── pointer_network.py       # 指针网络
│   │   ├── pointer_network_3stage.py # 3段式指针网络
│   │   ├── graph_builder.py         # 图构建器
│   │   ├── environment.py           # 环境模拟器
│   │   ├── rescheduling_env.py      # 重调度环境
│   │   ├── shapley_reward_v2.py     # Shapley奖励
│   │   └── submodular_selection_v2.py # 子模态选择
│   ├── data/                    # 数据模块
│   │   ├── dynamic_collect.py       # 动态数据收集
│   │   └── dynamic_collect_v2.py    # V2修复版
│   ├── tests/                   # 测试模块
│   │   ├── test_dynamic_collect.py
│   │   ├── test_dynamic_collect_extreme.py
│   │   ├── test_rescheduling.py
│   │   └── test_full_rescheduling_pipeline.py
│   ├── train_experiment_a.py    # 实验A训练
│   ├── train_experiment_b.py    # 实验B训练
│   ├── full_training_pipeline.py # 完整训练流程
│   ├── quick_training_test.py   # 快速测试
│   ├── config.py                # 配置文件
│   └── logger_config.py         # 日志配置
├── GA/                          # 遗传算法
├── FJSP/                        # 数据集
│   ├── Brandimarte/
│   ├── Barnes/
│   └── ...
└── logs/                        # 日志目录
```

---

## 2. 核心概念与数学基础

### 2.1 图神经网络 (GNN)

**异构图表示：**

FJSP可以建模为异构图 $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathcal{T})$

- **节点集合** $\mathcal{V} = \mathcal{V}_{op} \cup \mathcal{V}_{machine}$
  - $\mathcal{V}_{op}$：工序节点
  - $\mathcal{V}_{machine}$：机器节点

- **边集合** $\mathcal{E} = \mathcal{E}_{precedence} \cup \mathcal{E}_{compat} \cup \mathcal{E}_{conflict}$
  - $\mathcal{E}_{precedence}$：工序先后关系
  - $\mathcal{E}_{compat}$：工序-机器兼容性
  - $\mathcal{E}_{conflict}$：机器上的冲突关系

**消息传递机制：**

$$h_v^{(l+1)} = \text{UPDATE}^{(l)}\left(h_v^{(l)}, \text{AGGREGATE}^{(l)}\left(\{h_u^{(l)} : u \in \mathcal{N}(v)\}\right)\right)$$

其中：
- $h_v^{(l)}$：节点 $v$ 在第 $l$ 层的特征
- $\mathcal{N}(v)$：节点 $v$ 的邻居集合
- $\text{AGGREGATE}$：聚合函数（mean, sum, max）
- $\text{UPDATE}$：更新函数（通常用MLP）

**边感知注意力（Edge-Aware GAT）：**

$$\alpha_{ij} = \frac{\exp(\text{LeakyReLU}(a^T[Wh_i \| Wh_j \| We_{ij}]))}{\sum_{k \in \mathcal{N}(i)}\exp(\text{LeakyReLU}(a^T[Wh_i \| Wh_k \| We_{ik}]))}$$

$$h_i' = \sigma\left(\sum_{j \in \mathcal{N}(i)} \alpha_{ij} Wh_j\right)$$

其中 $e_{ij}$ 是边特征（加工时间）。

---

### 2.2 指针网络 (Pointer Network)

**注意力机制：**

给定上下文向量 $c$ 和候选集合 $\{h_1, h_2, ..., h_n\}$，指针网络输出选择概率：

$$u_i = v^T \tanh(W_c c + W_h h_i)$$

$$p_i = \frac{\exp(u_i)}{\sum_j \exp(u_j)}$$

**三段式指针网络：**

1. **工序选择：** $p(op_i | s) = \text{Pointer}(c_0, h_{op_i})$
2. **机器选择：** $p(m_j | s, op_i) = \text{Pointer}(c_1, h_{m_j})$
3. **插槽选择：** $p(slot_k | s, op_i, m_j) = \text{Pointer}(c_2, h_{slot_k})$

其中上下文向量递推更新：
- $c_0 = f_{global}(\{h_{op}\}, \{h_m\})$
- $c_1 = g(c_0, h_{op^*})$ （$op^*$是选中的工序）
- $c_2 = g(c_1, h_{m^*})$ （$m^*$是选中的机器）

---

### 2.3 模仿学习 (Imitation Learning)

**行为克隆 (Behavioral Cloning)：**

从专家演示 $\mathcal{D} = \{(s_i, a_i)\}_{i=1}^N$ 学习策略：

$$\min_\theta \sum_{(s,a) \in \mathcal{D}} -\log \pi_\theta(a|s)$$

**DAgger (Dataset Aggregation)：**

迭代收集数据，混合专家策略和当前策略：

$$\pi_{mix} = \beta \pi_{expert} + (1-\beta) \pi_\theta$$

其中 $\beta$ 随时间衰减。

**PPO (Proximal Policy Optimization)：**

$$L^{CLIP}(\theta) = \hat{\mathbb{E}}_t\left[\min(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t)\right]$$

其中 $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$ 是策略比率。

---

### 2.4 Shapley值

**定义：**

$$\phi_i(v) = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!(|N|-|S|-1)!}{|N|!}[v(S \cup \{i\}) - v(S)]$$

**在FJSP中的应用：**

将每个调度动作视为联盟博弈中的玩家，计算其对makespan减少的边际贡献。

**快速近似：**

$$\phi_i \approx \frac{1}{m} \sum_{j=1}^m [v(S_j \cup \{i\}) - v(S_j)]$$

其中 $S_j$ 是随机采样的子集。

---

### 2.5 子模态函数

**定义：**

函数 $f: 2^V \rightarrow \mathbb{R}$ 是子模态的，如果：

$$f(S \cup \{v\}) - f(S) \geq f(T \cup \{v\}) - f(T), \quad \forall S \subseteq T, v \notin T$$

**边际收益递减性质。**

**在数据选择中的应用：**

$$f(S) = \lambda \sum_{x \in S} u(x) + (1-\lambda) \cdot \text{coverage}(S)$$

其中 $u(x)$ 是不确定性，$\text{coverage}(S)$ 是多样性覆盖。

---

## 3. 数据收集模块

### 3.1 静态数据收集

**文件：** `IL/data/collect.py`

**功能：** 使用GA专家生成训练数据

**流程：**

```python
def collect_data(output_dir='data/collected'):
    # 1. 加载FJSP实例
    parm_mk, parm_fj = parse_fjs_file(filepath)
    
    # 2. 创建GA专家
    ga_expert = GAExpert(pop_size=30, iterations=30)
    
    # 3. 求解得到最优调度
    best_schedule = ga_expert.solve(env)
    
    # 4. 提取状态-动作对
    for step in range(num_steps):
        state = env.get_state()
        action = best_schedule[step]
        data.append((state, action))
        env.step(action)
    
    # 5. 保存数据
    save_pickle(data, output_file)
```

**输入：**
- `filepath`: FJSP问题文件路径
- `output_dir`: 输出目录

**输出：**
- `collected_data.pkl`: 包含状态-动作对的列表

---

### 3.2 动态数据收集（V2修复版）

**文件：** `IL/data/dynamic_collect_v2.py`

**功能：** 模拟紧急订单到达，收集重调度数据

**核心类：**

#### 3.2.1 PoissonJobGenerator

**数学模型：**

到达间隔服从指数分布：

$$\Delta t \sim \text{Exponential}(\beta), \quad \beta = \frac{1}{\lambda}$$

**代码：**

```python
class PoissonJobGenerator:
    def __init__(self, lambda_rate=0.5, ...):
        self.lambda_rate = lambda_rate
        self.beta = 1.0 / lambda_rate
    
    def generate_arrival_times(self, max_time: float) -> List[float]:
        arrival_times = []
        current_time = 0.0
        
        while current_time < max_time:
            delta_t = self.rng.exponential(self.beta)
            current_time += delta_t
            if current_time < max_time:
                arrival_times.append(current_time)
        
        return arrival_times
```

**输入：**
- `max_time`: 最大仿真时间
- `n_machines`: 机器数量

**输出：**
- `List[NewJob]`: 新工件列表，每个包含arrival_time

---

#### 3.2.2 ITW_ECT_Heuristic

**算法：** ITW-ECT (Idle Time Window - Earliest Completion Time)

**策略：**
1. **无损插入：** 优先寻找空闲时间窗
2. **有损插入：** 若无空闲窗，选择最早完工位置
3. **完工界限：** 检查 $C_{max}^{new} \leq C_{max}^{old} + \max(T_{new})$

**代码：**

```python
def schedule_new_job(self, new_job: NewJob, gantt: GanttChart, 
                    current_time: float) -> Tuple[...]:
    makespan_bound = self.old_makespan + new_job.total_proc_time
    
    for op_idx, op_proc_times in enumerate(new_job.processing_times):
        # 计算就绪时间
        if op_idx == 0:
            ready_time = max(current_time, new_job.arrival_time)
        else:
            ready_time = prev_start + prev_proc
        
        for machine_id, proc_time in op_proc_times:
            # 尝试无损插入
            idle_start = self._find_idle_in_schedule(...)
            
            if idle_start is not None:
                # 检查完工界限
                violation = max(0, projected_makespan - makespan_bound)
                if violation < best_violation:
                    best_candidate = (machine_id, idle_start)
            else:
                # 有损插入
                start_time = self._find_latest_end_in_schedule(...)
                # 同样检查界限
    
    return schedule, makespan, selected_machine, insert_after
```

**输入：**
- `new_job`: 新工件信息
- `gantt`: 当前甘特图
- `current_time`: 当前时间

**输出：**
- `schedule`: [(machine_id, start_time, proc_time), ...]
- `makespan`: 预计makespan
- `selected_machine`: 选中的机器
- `insert_after`: 插在哪个旧工序之后

---

#### 3.2.3 DynamicFJSPEnv

**功能：** 动态仿真环境

**核心方法：**

**`get_snapshot()` - 状态快照（修复时间轴泄漏）**

```python
def get_snapshot(self) -> Dict:
    # 深拷贝机器调度
    raw_schedules = copy.deepcopy(self.gantt.machine_schedules)
    
    # 隐藏未开工旧工序的未来时间信息
    for machine_id, schedule in enumerate(raw_schedules):
        for op in schedule:
            if not op.get('is_new', False) and op['start_time'] >= self.frozen_time:
                sanitized_op['start_time'] = -1.0  # 隐藏
                sanitized_op['end_time'] = -1.0
                sanitized_op['is_hidden'] = True
    
    snapshot = {
        'current_time': self.current_time,
        'frozen_time': self.frozen_time,
        'machine_schedules': sanitized_schedules,
        'gnn_features': self._extract_gnn_features(...)
    }
    
    return snapshot
```

**输入：** 无

**输出：**
- `snapshot`: 包含消毒后的调度、GNN特征

---

**`_cascade_right_shift()` - 级联右移（完整实现）**

```python
def _cascade_right_shift(self, machine_id: int, insert_pos: int, new_op_end: float):
    queue = deque()
    processed = set()
    
    # 初始：机器上插入位置之后的工序
    for i in range(insert_pos + 1, len(machine_schedule)):
        op = machine_schedule[i]
        if not op.get('is_new', False):
            queue.append(('machine', machine_id, i, new_op_end))
    
    # BFS级联传播
    while queue:
        op_type, loc_id, op_pos, required_start = queue.popleft()
        
        # 右移工序
        if op['start_time'] < required_start:
            shift = required_start - op['start_time']
            op['start_time'] += shift
            op['end_time'] += shift
            
            # 级联：同一机器后续工序
            for next_pos in range(op_pos + 1, len(schedule)):
                queue.append(('machine', machine_id, next_pos, op['end_time']))
            
            # 级联：同一Job后继工序
            for next_op in job_schedules[op['job_id']]:
                if next_op['op_idx'] > op['op_idx']:
                    queue.append(('machine', next_op['machine_id'], ...))
```

**输入：**
- `machine_id`: 机器ID
- `insert_pos`: 插入位置
- `new_op_end`: 新工序结束时间

**输出：** 无（修改内部状态）

---

**`run_simulation()` - 主仿真循环**

```python
def run_simulation(self, max_time: float) -> List[Dict]:
    # 生成泊松到达序列
    new_jobs = self.generator.generate_job_sequence(max_time, self.n_machines)
    
    for job in new_jobs:
        # 更新时间
        self.current_time = job.arrival_time
        self.frozen_time = self.current_time
        
        # 获取状态快照（消毒后）
        state = self.get_snapshot()
        
        # ITW-ECT规划
        schedule, makespan, machine, insert_after = self.heuristic.schedule_new_job(...)
        
        # 执行插入并级联右移
        self._execute_insertion(job, schedule, insert_after)
        
        # 记录数据
        data_point = {
            'state_snapshot': state,
            'new_job': job,
            'action_label': {
                'selected_machine': machine,
                'slot_index': slot_index,
                'insert_after': insert_after,
                'makespan': makespan
            }
        }
        self.collected_data.append(data_point)
    
    return self.collected_data
```

**输入：**
- `max_time`: 最大仿真时间

**输出：**
- `List[Dict]`: 收集的数据列表

---

## 4. 模型架构

### 4.1 统一模型V2

**文件：** `IL/core/unified_model_v2.py`

**类：** `UnifiedFJSPModelV2`

**架构图：**

```
Input: State (env_state, parm_mk)
  │
  ▼
┌─────────────────────────────────────┐
│  Graph Builder                      │
│  - 构建异构图                       │
│  - 节点：工序 + 机器                │
│  - 边：Precedence + Compat + Conflict│
└─────────────────────────────────────┘
  │
  ▼
┌─────────────────────────────────────┐
│  Edge-Aware GNN                     │
│  - 3层消息传递                      │
│  - 边特征：加工时间                 │
│  - 输出：节点嵌入                   │
└─────────────────────────────────────┘
  │
  ▼
┌─────────────────────────────────────┐
│  Context Encoder                    │
│  - 全局统计特征                     │
│  - 偏好编码（多目标）               │
└─────────────────────────────────────┘
  │
  ▼
┌─────────────────────────────────────┐
│  3-Stage Pointer Network            │
│  - Stage 1: 选工序                  │
│  - Stage 2: 选机器                  │
│  - Stage 3: 选插槽                  │
└─────────────────────────────────────┘
  │
  ▼
Output: (selected_op, selected_machine, selected_slot)
```

---

**`__init__` 方法：**

```python
def __init__(self,
             op_feature_dim: int = 16,
             machine_feature_dim: int = 16,
             gnn_hidden_dim: int = 64,
             gnn_output_dim: int = 64,
             gnn_layers: int = 3,
             preference_dim: int = 3,
             pointer_type: str = 'bilinear',
             dropout: float = 0.1,
             use_edge_aware: bool = True):
    
    # 多目标偏好编码
    self.preference_encoder = nn.Sequential(
        nn.Linear(preference_dim, 16),
        nn.ReLU(),
        nn.Linear(16, 16)
    )
    
    # 边感知GNN
    if use_edge_aware:
        self.gnn = EdgeAwareHeterogeneousGNN(...)
    
    # 指针网络
    self.op_pointer = BilinearPointer(...)
    self.machine_pointer = BilinearPointer(...)
```

---

**`forward` 方法：**

```python
def forward(self, state_dict, preference=None, mode='pointer'):
    """
    前向传播
    
    Args:
        state_dict: {'env_state': ..., 'parm_mk': ...}
        preference: 多目标偏好权重 [makespan, energy, tardiness]
        mode: 'pointer' 或 'traditional'
    
    Returns:
        op_logits: 工序选择logits
        machine_logits: 机器选择logits
        info: 额外信息
        value: 状态价值
    """
    # 1. 构建图
    graph_data = self.graph_builder.build_from_env(env_state, parm_mk)
    
    # 2. GNN编码
    op_embeddings, machine_embeddings = self.gnn(graph_data)
    
    # 3. 编码偏好
    if preference is not None:
        pref_encoded = self.preference_encoder(preference)
    
    # 4. 计算上下文
    context = self._compute_context(op_embeddings, machine_embeddings, pref_encoded)
    
    # 5. 指针网络选择
    if mode == 'pointer':
        op_logits, machine_logits = self._forward_pointer(context, ...)
    
    # 6. 价值估计
    value = self.value_head(context)
    
    return op_logits, machine_logits, info, value
```

**输入：**
- `state_dict`: 环境状态字典
- `preference`: 多目标偏好（可选）
- `mode`: 前向模式

**输出：**
- `op_logits`: [num_ops] 工序选择分数
- `machine_logits`: [num_machines] 机器选择分数
- `info`: 包含eligible_ops, masks等
- `value`: 状态价值估计

---

### 4.2 边感知GNN

**文件：** `IL/core/edge_aware_gnn.py`

**类：** `EdgeAwareHeterogeneousGNN`

**数学：**

**边感知注意力：**

$$\alpha_{ij}^{(e)} = \frac{\exp(\text{LeakyReLU}(a^T[Wh_i \| Wh_j \| W_e e_{ij}]))}{\sum_{k}\exp(...)}$$

**代码：**

```python
class EdgeAwareHeterogeneousGNN(nn.Module):
    def __init__(self, op_feature_dim=16, machine_feature_dim=16,
                 hidden_dim=64, output_dim=64, num_layers=3):
        
        # 输入投影
        self.op_proj = nn.Linear(op_feature_dim, hidden_dim)
        self.machine_proj = nn.Linear(machine_feature_dim, hidden_dim)
        
        # 边特征编码
        self.edge_encoder = nn.Sequential(
            nn.Linear(1, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )
        
        # 多层GNN
        self.precedence_layers = nn.ModuleList([
            EdgeAwareGATLayer(hidden_dim, edge_dim=1) 
            for _ in range(num_layers)
        ])
        self.compat_layers = nn.ModuleList([...])
        self.conflict_layers = nn.ModuleList([...])
    
    def forward(self, graph_data):
        # 初始化节点特征
        op_x = self.op_proj(graph_data['op_features'])
        machine_x = self.machine_proj(graph_data['machine_features'])
        x = torch.cat([op_x, machine_x], dim=0)
        
        # 多层消息传递
        for i in range(self.num_layers):
            # Precedence边
            x = self.precedence_layers[i](x, edge_precedence, None)
            # Machine compatibility边（带加工时间）
            x = self.compat_layers[i](x, edge_compat, edge_attr_compat)
            # Conflict边
            x = self.conflict_layers[i](x, edge_conflict, None)
        
        # 分离工序和机器嵌入
        op_embeddings = x[:num_op_nodes]
        machine_embeddings = x[num_op_nodes:]
        
        return op_embeddings, machine_embeddings
```

**输入：**
- `graph_data`: 包含节点特征、边索引、边属性的字典

**输出：**
- `op_embeddings`: [num_ops, hidden_dim] 工序嵌入
- `machine_embeddings`: [num_machines, hidden_dim] 机器嵌入

---

### 4.3 三段式指针网络

**文件：** `IL/core/pointer_network_3stage.py`

**类：** `ThreeStagePointer`

**架构：**

```
Context c0
    │
    ▼
┌─────────────┐    ┌─────────────┐
│  Op Pointer │───▶│  Select op* │
└─────────────┘    └─────────────┘
    │                      │
    ▼                      ▼
[c0, h_op*]           h_op*
    │                      │
    ▼                      ▼
┌─────────────┐    ┌─────────────┐
│ Machine Ptr │───▶│  Select m*  │
└─────────────┘    └─────────────┘
    │                      │
    ▼                      ▼
[c1, h_m*]            h_m*
    │                      │
    ▼                      ▼
┌─────────────┐    ┌─────────────┐
│  Slot Ptr   │───▶│ Select slot*│
└─────────────┘    └─────────────┘
```

**代码：**

```python
class ThreeStagePointer(nn.Module):
    def __init__(self, op_feature_dim=20, machine_feature_dim=16,
                 hidden_dim=128, context_dim=128):
        
        # 编码器
        self.op_encoder = nn.Sequential(...)
        self.machine_encoder = nn.Sequential(...)
        
        # Stage 1: 选工序
        self.op_pointer = BilinearPointer(context_dim, hidden_dim)
        
        # Stage 2: 选机器
        self.op_to_machine = nn.Linear(context_dim + hidden_dim, context_dim)
        self.machine_pointer = BilinearPointer(context_dim, hidden_dim)
        
        # Stage 3: 选插槽
        self.context_to_slot = nn.Linear(context_dim + hidden_dim, context_dim)
        self.slot_pointer = BilinearPointer(context_dim, hidden_dim)
    
    def forward(self, graph_data, new_op_mask, machine_mask, slot_candidates):
        # 编码特征
        op_encoded = self.op_encoder(graph_data['op_features'])
        machine_encoded = self.machine_encoder(graph_data['machine_features'])
        
        # 计算全局上下文
        context = self.context_encoder(
            torch.cat([op_encoded.mean(0), machine_encoded.mean(0)])
        )
        
        # Stage 1: 选新工序
        op_logits = self.op_pointer(context, op_encoded, new_op_mask)
        
        # 获取选中工序特征
        op_probs = F.softmax(op_logits, dim=0)
        selected_op_feature = torch.matmul(op_probs.unsqueeze(0), op_encoded).squeeze(0)
        
        # Stage 2: 选机器
        context_for_machine = self.op_to_machine(
            torch.cat([context, selected_op_feature])
        )
        machine_logits = self.machine_pointer(context_for_machine, 
                                             machine_encoded, machine_mask)
        
        # 获取选中机器特征
        machine_probs = F.softmax(machine_logits, dim=0)
        selected_machine_feature = torch.matmul(machine_probs.unsqueeze(0), 
                                               machine_encoded).squeeze(0)
        
        # Stage 3: 选插槽
        context_for_slot = self.context_to_slot(
            torch.cat([context_for_machine, selected_machine_feature])
        )
        slot_encoded = self.op_encoder(slot_candidates)
        slot_logits = self.slot_pointer(context_for_slot, slot_encoded)
        
        return op_logits, machine_logits, slot_logits
```

**输入：**
- `graph_data`: 图数据
- `new_op_mask`: 新工序mask
- `machine_mask`: 机器mask
- `slot_candidates`: 插槽候选特征

**输出：**
- `op_logits`: [num_ops]
- `machine_logits`: [num_machines]
- `slot_logits`: [num_slots]

---

## 5. 训练流程

### 5.1 行为克隆 (Behavioral Cloning)

**文件：** `IL/full_training_pipeline.py`

**函数：** `stage2_behavior_cloning()`

**算法：**

$$\mathcal{L}_{BC} = -\sum_{(s,a) \in \mathcal{D}} \log \pi_\theta(a|s)$$

**代码：**

```python
def stage2_behavior_cloning(data, n_epochs=50, batch_size=32):
    model = create_unified_model_v2(config, device=device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    for epoch in range(n_epochs):
        model.train()
        
        for batch in data_loader:
            optimizer.zero_grad()
            
            # 前向传播
            op_logits, machine_logits, info, value = model(state_dict)
            
            # 计算损失
            op_loss = F.cross_entropy(op_logits, target_op)
            machine_loss = F.cross_entropy(machine_logits, target_machine)
            loss = op_loss + machine_loss
            
            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
```

---

### 5.2 DAgger训练

**算法：**

$$\mathcal{D}_{new} = \{(s, \pi_{expert}(s)) : s \sim d_{\pi_{mix}}\}$$

$$\pi_{mix} = \beta \pi_{expert} + (1-\beta) \pi_\theta$$

**代码：**

```python
def stage3_dagger_training(model, n_iterations=10):
    for iteration in range(n_iterations):
        # 1. 收集新数据
        new_data = []
        for episode in range(n_episodes):
            state = env.reset()
            done = False
            
            while not done:
                # 混合策略
                if random.random() < beta:
                    action = expert.select_action(state)
                else:
                    action = model.select_action(state)
                
                # 记录状态
                new_data.append((state, expert.select_action(state)))
                
                state, reward, done, _ = env.step(action)
        
        # 2. 合并数据
        aggregated_data.extend(new_data)
        
        # 3. 重新训练
        train_behavior_cloning(aggregated_data)
        
        # 4. 衰减beta
        beta *= beta_decay
```

---

### 5.3 PPO微调

**目标函数：**

$$L^{CLIP}(\theta) = \hat{\mathbb{E}}_t\left[\min(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t)\right]$$

**代码：**

```python
def stage4_ppo_finetuning(model, n_iterations=20):
    optimizer = optim.Adam(model.parameters(), lr=3e-4)
    
    for iteration in range(n_iterations):
        # 1. 收集轨迹
        trajectory = collect_trajectory(env, model)
        
        # 2. 计算优势函数
        advantages = compute_gae(trajectory, gamma=0.99, lambda=0.95)
        
        # 3. 多次更新
        for epoch in range(ppo_epochs):
            for batch in trajectory_loader:
                # 计算新策略概率
                new_op_logits, new_machine_logits, _, new_value = model(state)
                
                # 策略比率
                ratio = torch.exp(new_log_prob - old_log_prob)
                
                # Clipped损失
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1-clip, 1+clip) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # 价值损失
                value_loss = F.mse_loss(new_value, returns)
                
                # 熵奖励
                entropy_loss = -entropy_coef * entropy
                
                loss = policy_loss + value_coef * value_loss + entropy_loss
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
```

---

## 6. 测试与评估

### 6.1 单元测试

**文件：** `IL/tests/test_dynamic_collect.py`

**测试内容：**

```python
def test_poisson_generator():
    """测试泊松到达生成"""
    generator = PoissonJobGenerator(lambda_rate=0.5)
    arrival_times = generator.generate_arrival_times(100.0)
    
    # 验证指数分布特性
    intervals = np.diff(arrival_times)
    mean_interval = np.mean(intervals)
    expected_interval = 1.0 / 0.5
    
    assert abs(mean_interval - expected_interval) < 0.5

def test_itw_ect_heuristic():
    """测试ITW-ECT启发式"""
    heuristic = ITW_ECT_Heuristic()
    schedule, makespan = heuristic.schedule_new_job(new_job, gantt, current_time)
    
    # 验证调度有效性
    assert schedule is not None
    assert makespan > 0
    assert len(schedule) == new_job.n_operations
```

---

### 6.2 极限测试

**文件：** `IL/tests/test_dynamic_collect_extreme.py`

**验证器类：** `ExtremeTestValidator`

**断言检查：**

```python
def validate_no_collision(self, gantt, context):
    """Assert 1: 无物理碰撞"""
    for machine_id in range(n_machines):
        schedule = gantt.get_machine_schedule(machine_id)
        sorted_ops = sorted(schedule, key=lambda x: x['start_time'])
        
        for i in range(len(sorted_ops) - 1):
            op1, op2 = sorted_ops[i], sorted_ops[i + 1]
            assert op1['end_time'] <= op2['start_time'], "Collision detected!"

def validate_process_constraint(self, gantt, context):
    """Assert 2: 无工艺冲突"""
    for job_id, job_ops in gantt.job_schedules.items():
        sorted_ops = sorted(job_ops, key=lambda x: x['op_idx'])
        
        for i in range(len(sorted_ops) - 1):
            op1, op2 = sorted_ops[i], sorted_ops[i + 1]
            assert op2['start_time'] >= op1['end_time'], "Process violation!"

def validate_stability(self, gantt, context):
    """Assert 3: 稳定性保障"""
    for machine_id in range(n_machines):
        current_old_ops = [(op['job_id'], op['op_idx']) 
                          for op in schedule if not op.get('is_new')]
        
        # 检查相对顺序与base schedule一致
        original_sequence = self.old_op_sequences[machine_id]
        assert check_relative_order(current_old_ops, original_sequence)

def validate_makespan_bound(self, gantt, new_job, context):
    """Assert 4: Makespan界限"""
    current_makespan = max(op['end_time'] for machine in gantt.machine_schedules 
                          for op in machine)
    makespan_bound = self.old_makespan + new_job.total_proc_time
    assert current_makespan <= makespan_bound, "Makespan bound violated!"
```

---

## 7. 重调度系统

### 7.1 重调度环境

**文件：** `IL/core/rescheduling_env.py`

**类：** `ReschedulingEnv`

**核心方法：**

**`step_insert()` - 执行插入**

```python
def step_insert(self, new_op_job_id, new_op_idx, machine_id, 
                insert_after, proc_time, ready_time):
    """
    执行插入动作
    
    Args:
        new_op_job_id: 新工序的工件ID
        new_op_idx: 新工序在工件中的索引
        machine_id: 目标机器
        insert_after: 插在哪个旧工序之后
        proc_time: 加工时间
        ready_time: 工件就绪时间
    
    Returns:
        reward: 奖励值
        done: 是否完成
        info: 额外信息
    """
    # 1. 计算插入开始时间
    insert_start_time = self._compute_insert_start_time(...)
    
    # 2. 添加工序
    new_op = {
        'job_id': new_op_job_id,
        'op_idx': new_op_idx,
        'start_time': insert_start_time,
        'end_time': insert_start_time + proc_time,
        'is_new': True
    }
    self.gantt.add_operation(machine_id, ..., is_new=True)
    
    # 3. 右移冲突的旧工序
    shift_amount = self._right_shift_conflicting_ops(...)
    
    # 4. 级联传播
    self._cascade_propagate(machine_id, insert_pos)
    
    # 5. 计算奖励
    reward = self._compute_reward(new_makespan, old_makespan, shift_amount)
    
    return reward, done, info
```

---

**奖励计算：**

$$R = R_{makespan} + R_{shift} + R_{bound}$$

其中：
- $R_{makespan} = -(C_{max}^{new} - C_{max}^{old})$：Makespan改善
- $R_{shift} = -\alpha \sum \text{shift}_i$：稳定性惩罚
- $R_{bound} = \begin{cases} -\beta & \text{if } C_{max}^{new} > C_{max}^{old} + \max(T_j) \\ 0 & \text{otherwise} \end{cases}$：越界惩罚

**代码：**

```python
def _compute_reward(self, new_makespan, old_makespan, shift_amount):
    # Makespan奖励
    r_makespan = -(new_makespan - self.old_makespan)
    
    # 稳定性惩罚
    r_shift = -self.alpha_shift * self.state.total_shift
    
    # 越界惩罚
    makespan_bound = self.old_makespan + max_new_proc_time
    if new_makespan > makespan_bound:
        r_bound = -self.beta_bound
    else:
        r_bound = 0.0
    
    return r_makespan + r_shift + r_bound
```

---

### 7.2 重调度图构建

**文件：** `IL/core/rescheduling_graph_builder.py`

**扩展特征：**

```python
def _build_rescheduling_features(self, job_id, op_idx,
                                 old_schedule, new_job_ids):
    """
    构建重调度特征（4维）
    
    1. is_scheduled: 是否已调度（旧工序）
    2. is_new_job: 是否新工件
    3. scheduled_start_time: 计划开始时间（-1表示未调度）
    4. scheduled_end_time: 计划结束时间（-1表示未调度）
    """
    features = []
    
    # 1. 是否已调度
    is_scheduled = 1.0 if job_id in old_schedule else 0.0
    features.append(is_scheduled)
    
    # 2. 是否新工件
    is_new_job = 1.0 if job_id in new_job_ids else 0.0
    features.append(is_new_job)
    
    # 3-4. 计划时间
    if is_scheduled:
        features.append(scheduled_start / 1000.0)
        features.append(scheduled_end / 1000.0)
    else:
        features.extend([-1.0, -1.0])
    
    return features
```

---

## 8. 代码结构详解

### 8.1 配置系统

**文件：** `IL/config.py`, `IL/config.json`

**配置项：**

```python
@dataclass
class Config:
    # 路径
    ROOT_DIR: str = "D:/yolo/fjsp_jyh"
    
    # 网络架构
    FEATURE_DIM: int = 16
    GNN_HIDDEN_DIM: int = 64
    GNN_OUTPUT_DIM: int = 64
    GNN_LAYERS: int = 3
    
    # 训练
    BATCH_SIZE: int = 256
    LEARNING_RATE: float = 1e-4
    NUM_EPOCHS: int = 50
    
    # DAgger
    DAGGER_ITERATIONS: int = 3
    BETA_INITIAL: float = 0.7
    BETA_DECAY: float = 0.8
    
    # PPO
    PPO_CLIP: float = 0.2
    PPO_EPOCHS: int = 4
    GAMMA: float = 0.99
    GAE_LAMBDA: float = 0.95
```

---

### 8.2 日志系统

**文件：** `IL/logger_config.py`

**使用：**

```python
from logger_config import get_logger

logger = get_logger('module_name')

logger.info("Information message")
logger.warning("Warning message")
logger.error("Error message")
```

**特性：**
- 自动创建日志目录 `logs/YYYYMMDD/`
- 同时输出到文件和控制台
- 统一格式：`[时间] [级别] [模块] 消息`

---

## 9. 使用指南

### 9.1 快速开始

```bash
# 1. 收集数据
cd IL
python data/dynamic_collect_v2.py

# 2. 快速训练测试
python quick_training_test.py

# 3. 完整训练
python full_training_pipeline.py

# 4. 运行测试
python tests/test_dynamic_collect_extreme.py
```

---

### 9.2 自定义训练

```python
from data.dynamic_collect_v2 import collect_dynamic_data_v2
from core.unified_model_v2 import create_unified_model_v2

# 1. 收集数据
data_file = collect_dynamic_data_v2(
    base_problem_file='FJSP/Brandimarte/mk01.fjs',
    lambda_rate=0.5,
    max_time=1000.0
)

# 2. 创建模型
model = create_unified_model_v2(config, device='cuda')

# 3. 训练
# ... (参见训练流程章节)
```

---

## 10. 故障排查

### 10.1 常见问题

**Q: CUDA out of memory**

A: 减小batch_size或GNN隐藏层维度

```python
config.BATCH_SIZE = 128
config.GNN_HIDDEN_DIM = 32
```

**Q: 训练损失不下降**

A: 检查学习率，尝试更小的值

```python
optimizer = optim.Adam(model.parameters(), lr=1e-4)  # 减小学习率
```

**Q: 碰撞检测失败**

A: 检查级联右移逻辑，确保所有冲突都被处理

---

### 10.2 调试技巧

**启用详细日志：**

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

**可视化甘特图：**

```python
from utils.visualization import plot_gantt
plot_gantt(gantt, save_path='gantt.png')
```

**检查模型输出：**

```python
with torch.no_grad():
    op_logits, machine_logits, info, value = model(state)
    print(f"Op logits: {op_logits}")
    print(f"Selected op: {op_logits.argmax()}")
```

---

## 附录

### A. 数学符号表

| 符号 | 含义 |
|-----|------|
| $n$ | 工件数量 |
| $m$ | 机器数量 |
| $O_{i,j}$ | 工件$i$的第$j$道工序 |
| $p_{i,j,k}$ | 工序$O_{i,j}$在机器$k$上的加工时间 |
| $s_{i,j}$ | 工序$O_{i,j}$的开始时间 |
| $C_{max}$ | Makespan（最大完工时间） |
| $\lambda$ | 泊松到达率 |
| $\alpha$ | 稳定性惩罚系数 |
| $\beta$ | 越界惩罚系数 |

### B. 文件索引

| 文件 | 功能 |
|-----|------|
| `dynamic_collect_v2.py` | 动态数据收集（修复版） |
| `unified_model_v2.py` | 统一模型V2 |
| `pointer_network_3stage.py` | 三段式指针网络 |
| `rescheduling_env.py` | 重调度环境 |
| `edge_aware_gnn.py` | 边感知GNN |
| `test_dynamic_collect_extreme.py` | 极限测试 |

---

**文档版本：** 1.0  
**最后更新：** 2026-04-02  
**作者：** AI Assistant
