**【角色设定与任务目标】**

你现在是一位精通学术论文图表规范的首席数据可视化工程师（Data Visualization Engineer）。我们需要为当前的多目标柔性作业车间（FJSP）项目编写一个全局的可视化引擎 `core/visualizer.py`，并将其自动挂载到我们的训练、测试、重调度和消融实验流水线中。

**【全局样式约束 (Global Styling)】**

在编写 `matplotlib` 和 `seaborn` 代码前，请在全局强制设置以下学术排版规范：

1. 字体：强制使用 `Times New Roman`（英文与数字）或宋体（中文）。
2. 导出格式：所有图表强制保存为无损的 `.svg` 或 `.pdf` 矢量格式，并辅以 `dpi=300` 的 `.png` 预览图。
3. 配色：使用色盲友好的高级学术色系（如 Seaborn 的 `deep` 或 `colorblind` 调色板），避免高饱和度的大红大绿。

**【核心开发任务：分场景图表生成】**

请在 `core/visualizer.py` 中实现以下四大类可视化功能，并说明需要在哪个运行脚本中调用它们：

**一、 训练与数据阶段 (Training & Data Efficiency)**

1. `plot_submodular_efficiency(random_stats, submodular_stats)`:
   * **图表类型** ：对比折线图。
   * **横坐标** ：收集的专家样本数量； **纵坐标** ：消耗的 GA 专家计算时间（秒）。
   * **目的** ：证明子模优化采样比纯随机采样具有更高的数据获取效率。
2. `plot_ppo_convergence(rewards, makespans, losses)`:
   * **图表类型** ：多子图平滑折线图（带有置信区间/阴影区域）。
   * **目的** ：展示 PPO 微调阶段（使用 Shapley 密集奖励）使得 Makespan 稳定下降并收敛的过程。

**二、 静态测试与评估阶段 (Static Evaluation)**

1. `plot_pareto_front_3d(ga_solutions, model_solutions)`:
   * **图表类型** ：3D 散点图（Makespan vs 能耗 vs 总拖期）。
   * **视觉设计** ：用不同的颜色（和半透明度）区分专家帕累托前沿和神经网络 Zero-shot 输出的帕累托前沿。
2. `plot_sota_gap_comparison(baseline_gaps, our_gaps, instance_names)`:
   * **图表类型** ：分组柱状图（Grouped Bar Chart）。
   * **目的** ：在 Brandimarte 基准（mk01-mk10）上，对比纯启发式、传统 GA 与我们统一模型的 GAP 值。
3. `plot_high_res_gantt(job_seq, machine_seq, start_times, proc_times)`:
   * **图表类型** ：学术级甘特图。
   * **视觉设计** ：同一 Job 使用同一颜色，必须标注出关键的工序 ID，要求布局极度紧凑。

**三、 动态插单重调度阶段 (Dynamic Rescheduling)**

1. `plot_reschedule_before_after(base_gantt_data, new_gantt_data, new_job_ids)`:
   * **图表类型** ：上下双层对比甘特图（Subplots: Before vs After）。
   * **视觉设计** ：上图展示旧调度及空闲时间窗；下图展示插入后的结果。必须用高亮颜色（如暗红色）和边框突出显示 **新插入的紧急工序** ，以此证明旧工单顺序未被打乱（稳定性）。
2. `plot_stability_vs_makespan(lambda_rates, shift_penalties, makespans)`:
   * **图表类型** ：双 Y 轴折线图（Dual Y-axis Line Plot）。
   * **目的** ：横坐标为泊松到达率 **$\lambda$**。左 Y 轴展示 **$C_{max}$** 的增长趋势，右 Y 轴展示级联右移带来的总偏移量，论证模型在极压环境下的权衡能力。

**四、 消融实验阶段 (Ablation Study)**

1. `plot_ablation_comparison(ablation_results_dict)`:
   * **图表类型** ：带有误差棒（Error Bars）的并列柱状图或箱线图（Boxplot）。
   * **对比维度** ：Base (MLP) vs +GNN vs +DAgger vs +Shapley PPO。
   * **纵坐标** ：验证集上的平均 GAP 缩小百分比。

**【输出要求】**

请输出完整的 `core/visualizer.py` 源码。针对甘特图的绘制，请务必处理好文本标签重叠的问题（在密集的工序块中自动隐藏文字或旋转角度）。
