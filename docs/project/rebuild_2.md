**【角色设定与任务目标】**
你现在是一位顶尖的运筹学与深度强化学习算法专家。我需要在现有的 `GNN + Pointer Network` 柔性作业车间调度（FJSP）框架上，开发一个针对**“紧急插单重调度 (Rush Order Insertion / Rescheduling)”**的算法模块。

我们的目标是：在已知一个旧的完整调度甘特图（Old Schedule）的基础上，来了若干个新工件（New Jobs）。模型需要自动学会**“插队”**，即把新工序精准地插入到旧工序的空隙中。在此之前，我们已经通过启发式生成了格式为 `(State_Snapshot, New_Job_Features, Action_Labels)` 的预训练数据。

**【数学与物理约束】**

1. **稳定性约束 (Stability)**：旧工件的相对加工顺序绝对不能改变。如果新工件插队导致时间重叠，旧工件只能整体向右平移（Right-Shift）。
2. **完工时间界限 (Makespan Bound)**：必须满足 $C_{max}^{new} \le C_{max}^{old} + \max_{j \in New}(T_j)$，其中 $T_j$ 是新工件 $j$ 的总加工时间。

请基于我现有的 `environment.py`, `graph_builder.py` 和 `pointer_network.py`，实现以下架构改造：

**一、 Graph Builder 改造：异质节点的扩充**

1. 在 `graph_builder.py` 中，工序节点特征增加维度：
   * `is_scheduled` (0或1)：是否为旧调度中已经排好位置的工序。
   * `is_new_job` (0或1)：是否为本次新插入的紧急工单。
   * `scheduled_start_time` / `scheduled_end_time`：对于已调度的旧工序，传入其在原甘特图中的时间；对于未调度的新工序，设为 -1。
2. 边特征保持不变（Precedence, Machine Compat, Conflict）。

**二、 Pointer Network 改造：升维为“三段式指针 (3-Stage Pointer)”**
现有的双段指针（选工序 -> 选机器）需要升级，增加**第三段：选插槽（Slot Pointer）**。请在 `pointer_network.py` 中实现如下逻辑：

1. **Step 1: 选新工序 (`op_pointer`)**。Mask 屏蔽所有旧工序和未就绪的新工序，只允许网络在“可执行的新工序”中打分，输出 `selected_new_op`。
2. **Step 2: 选机器 (`machine_pointer`)**。基于 `selected_new_op` 的特征更新 Context，Mask 屏蔽不兼容机器，输出 `selected_machine`。
3. **Step 3: 选插槽 (`slot_pointer`) 【核心创新】**。
   * 基于前两步的 Context，网络需要决定把这个新工序插在 `selected_machine` 的哪个位置。
   * **候选集 (Candidates)**：当前 `selected_machine` 上已经排布的所有旧工序节点，外加一个虚拟的 `[START]` 节点（代表插在机器最前面）。
   * **物理意义**：如果 Pointer 选中了旧工序节点 $O_k$，意味着新工序紧贴在 $O_k$ 之后插入。请使用双线性注意力机制（Bilinear Attention）计算 Logits。

**三、 Environment 改造：插队与右移模拟器**
在 `environment.py` 中增加一个新的 `step_insert(new_op, machine_id, insert_after_old_op)` 函数：

1. **插入逻辑**：计算新工序的实际开工时间 $S_{new} = \max(\text{新工件就绪时间}, \text{前序旧工序 } O_k \text{ 的完工时间})$。
2. **右移逻辑 (Right-Shift)**：检查新工序的完工时间是否与 $O_{k+1}$ 重叠。如果重叠，强制 $O_{k+1}$ 开工时间向右推移（延迟），并级联推移 $O_{k+1}$ 所在的 Job 以及同机器后续工序的时间。
3. **Reward 设计**：
   * **稳定性惩罚**：$R_{shift} = - \alpha \sum (\text{旧工序开工时间的总偏移量})$
   * **越界惩罚**：计算新的 Makespan。如果 $C_{max}^{new} > C_{max}^{old} + \max(T_j)$，给予极大的负奖励（例如 -1000）。
   * **完工奖励**：加上传统的 Makespan 缩减奖励。

请给出这三个核心文件改造的代码草稿。
