
**【角色设定与任务目标】**
你现在是一位精通运筹学与强化学习的算法工程师。我们正在开发基于 `GNN + 3-Stage Pointer Network` 的柔性作业车间动态重调度（FJSP Rescheduling）算法。

前置任务中，我们确定了使用**“ITW-ECT (基于空闲时间窗的最早完工时间插入)”**启发式规则来生成预训练数据。
现在，我需要你编写用于生成这些海量预训练数据的核心脚本 `data/dynamic_collect.py`。其中，紧急新订单的到达规律必须**严格模拟泊松过程（Poisson Process）**。

**【核心逻辑与数学定义】**

1. **泊松到达生成器**：

   * 定义到达率参数 $\lambda$ (Lambda)，表示单位时间内紧急订单的平均到达个数。
   * 两个相邻紧急订单的到达时间间隔 $\Delta t$ 服从指数分布：$\Delta t \sim \text{Exponential}(\beta)$，其中尺度参数 $\beta = 1/\lambda$。
   * 新工件 $i$ 的绝对到达时间（就绪时间）计算为：$Arrival\_Time_i = Arrival\_Time_{i-1} + \Delta t_i$。
2. **动态仿真时间轴 (Timeline Simulation)**：

   * 首先使用现有的 GA 或基础启发式，生成一个初始的静态调度（Base Schedule），记录下每个旧工序的计划开工和完工时间。
   * 启动时间推进模拟（Time-stepping）。当模拟时间轴推进到某个紧急订单的 $Arrival\_Time$ 时，触发**“重调度事件 (Rescheduling Event)”**。
3. **触发 ITW-ECT 启发式并打标签 (Data Labeling)**：

   * **获取当前状态 (State)**：截取在 $Arrival\_Time$ 这一时刻的“车间快照”。所有在此时刻之前已经开工的旧工序视为不可更改的“已固化历史”；在此时刻之后未开工的旧工序视为“可推延的未来”。这个状态将作为我们网络输入的图特征。
   * **计算动作 (Action)**：使用 ITW-ECT 算法，在这个包含已固化和未固化任务的甘特图上寻找最佳的插槽（Slot）。
   * **记录数据**：保存三元组 `(State_Snapshot, New_Job_Features, Action_Labels)`，其中 `Action_Labels` 对应 3-Stage Pointer 的训练目标 `(selected_new_op, selected_machine, selected_slot)`。
   * **更新环境**：执行该插入动作（如果有重叠则级联右移未固化的旧工序），更新甘特图，继续推进时间轴直到下一个泊松到达事件。

**【代码输出要求】**
请提供 `data/dynamic_collect.py` 的核心代码实现。具体需要包含：

1. 一个 `PoissonJobGenerator` 类，负责根据 `lambda_rate` 使用 `numpy.random.exponential` 生成带有 `arrival_time` 和随机工序特征的新工件序列。
2. 一个 `ITW_ECT_Heuristic` 模块，实现“寻找无损空闲时间窗”以及“有损级联右移”的逻辑，输出 `(machine_id, slot_id)`。
3. 一个 `DynamicFJSPEnv` 包装器，负责维护时间轴、触发事件、切片提取当前状态（Snapshot），并将收集到的数据保存为 `.pkl` 文件。
