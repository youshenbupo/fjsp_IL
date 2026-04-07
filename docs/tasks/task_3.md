### 任务三：超参数演化搜索框架 (Hyperparameter Evolution Engine)

不要手动去调学习率、PPO 的 Clip Ratio 或者子模优化的权重 **$\lambda$** 了。让它写一个基于贝叶斯优化（Bayesian Optimization）或遗传算法的超参数搜索框架。

> **【系统指令：构建超参数自动演化引擎】**
>
> 为了榨干 3-Stage Pointer Network 和 PPO 的最后一点性能，我们需要一个极其专业的超参数搜索框架 `hyper_tuner.py`。
>
> **【开发需求】**
>
> 1. 请集成 `Optuna` 或 `Ray Tune` 库，为我们的系统构建搜索空间。
> 2. **需要搜索的核心参数空间** ：
>
> * GNN 结构：`hidden_dim` **$\in [32, 64, 128]$**, `num_heads` **$\in [2, 4, 8]$**。
> * 子模优化：多样性与不确定性的权衡参数 **$\lambda \in [0.1, 0.9]$**。
> * PPO 微调：`clip_ratio`, `gamma`, Shapley Reward 的缩放系数。
>
> 1. **多保真度评估（Multi-Fidelity Evaluation）** ：为节省算力，请实现一种机制：在搜索早期只用 5 个算例训练 10 个 Epoch；对于表现好的参数组，自动升级到 20 个算例训练 50 个 Epoch。
>
> 请输出详尽的架构设计思路和完整的 Python 脚本。
>
