### 任务二：推导并生成论文的“核心数学公式与伪代码” (LaTeX & Pseudocode Generation)

写论文最痛苦的莫过于用 LaTeX 敲打那些长篇大论的数学证明和精美的算法伪代码。既然它已经完全理解了你的代码，让它直接把代码逆向翻译成顶级期刊格式的 LaTeX 源码。

> **【系统指令：开启学术论文数学与方法论 Drafting 模式】**
>
> 作为本项目的理论研究员，请你仔细审视我们已经实现的“基于子模优化的 DAgger”以及“基于 Shapley Value 的信用分配”代码模块。现在，你需要输出用于直接插入 IEEE Transactions 期刊论文的 LaTeX 源码。
>
> **【需要生成的 LaTeX 内容】**
>
> 1. **严谨的数学模型定义** ：请用 LaTeX 写出动态插单重调度问题的目标函数，以及稳定性约束和完工时间界限约束的数学表达式。
> 2. **核心算法伪代码（Algorithm 格式）** ：
>
> * 请使用 `algorithm2e` 或 `algorithmicx` 宏包，生成 **Algorithm 1: Submodular-Driven DAgger for FJSP** 的完整伪代码。
> * 生成 **Algorithm 2: ITW-ECT (Idle-Time-Window Earliest Completion Time) Insertion Heuristic** 的逻辑伪代码。
>
> 1. **理论边界分析（Theorem & Proof）** ：
>
> * 请编写一个 Lemma（引理），用数学语言描述“使用设施选址函数进行子模最大化采样，贪心算法能保证 **$(1-1/e)$** 的近似比”。
> * 结合我们的 FJSP 特征相似度计算，给出一个精炼的 Proof（证明）段落。
>
> 请充分消耗你的 Tokens，确保 LaTeX 代码可以直接编译，数学符号极其严谨，专业术语地道。
>
