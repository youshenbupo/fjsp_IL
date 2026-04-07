# 项目文档索引

本文档提供项目所有文档的快速导航，帮助您快速找到所需信息。

---

## 📚 文档分类

### 1. 项目概况文档

| 文档 | 定位 | 主要内容 |
|------|------|----------|
| [README.md](README.md) | 项目入口 | 项目简介、快速开始、项目结构 |
| [DOCUMENT_INDEX.md](DOCUMENT_INDEX.md) | 文档索引 | 本文档，所有文档的导航 |

### 2. 完整项目文档

| 文档 | 定位 | 主要内容 |
|------|------|----------|
| [COMPLETE_PROJECT_DOCUMENTATION.md](COMPLETE_PROJECT_DOCUMENTATION.md) | 完整技术文档 | 数学模型、算法详解、代码说明、API文档 |
| [PROJECT_REVIEW_AND_FIXES.md](PROJECT_REVIEW_AND_FIXES.md) | 项目回顾 | Bug修复记录、代码质量评估、建议 |
| [FINAL_BUGFIX_LOG.md](FINAL_BUGFIX_LOG.md) | 最终修复 | 导入路径、函数一致性、配置项修复（2026-04-02） |
| [NIGHTLY_EVOLUTION_LOG.md](NIGHTLY_EVOLUTION_LOG.md) | 进化日志 | 代码审计、压力测试、修复方案 |

### 3. IL模块文档

| 文档 | 定位 | 主要内容 |
|------|------|----------|
| [IL/README.md](IL/README.md) | IL模块索引 | 快速导航、文档索引、实验方案 |
| [IL/README_IL.md](IL/README_IL.md) | IL详细文档 | 完整技术说明、所有代码文件功能 |

### 4. 改进说明文档

| 文档 | 定位 | 主要内容 |
|------|------|----------|
| [IL/IMPROVEMENTS_V2.md](IL/IMPROVEMENTS_V2.md) | 改进1-4 | 多目标、边感知GNN、不确定性DAgger、MCTS |
| [IL/IMPROVEMENTS_V3.md](IL/IMPROVEMENTS_V3.md) | 改进5-6 | Shapley奖励、子模优化（博弈论创新） |
| [IL/ARCHITECTURE_REFACTORING.md](IL/ARCHITECTURE_REFACTORING.md) | 架构重构 | 实验方案A/B设计、解决"缝合怪"问题 |

### 5. 验证与测试文档

| 文档 | 定位 | 主要内容 |
|------|------|----------|
| [IL/VERIFICATION_REPORT.md](IL/VERIFICATION_REPORT.md) | 代码验证 | 模块验证、Bug修复、训练测试 |
| [IL/TEST_RESULTS.md](IL/TEST_RESULTS.md) | 实验结果 | Brandimarte测试集结果、实验A/B结果 |
| [IL/VISUALIZATION.md](IL/VISUALIZATION.md) | 可视化 | 训练/评估可视化输出说明 |

### 6. 任务完成报告

| 文档 | 定位 | 主要内容 |
|------|------|----------|
| [TASK_1_COMPLETE.md](TASK_1_COMPLETE.md) | 消融实验 | 27组消融实验框架、run_ablations.py说明 |
| [TASK_2_COMPLETE.md](TASK_2_COMPLETE.md) | LaTeX论文 | 数学公式、算法伪代码、理论证明 |
| [TASK_3_COMPLETE.md](TASK_3_COMPLETE.md) | 超参数调优 | Optuna多保真度搜索框架 |

### 7. 辅助文档

| 文档 | 定位 | 主要内容 |
|------|------|----------|
| [ABLACTION_STUDY_GUIDE.md](ABLACTION_STUDY_GUIDE.md) | 消融实验指南 | 消融实验使用指南 |
| [LOGGING_GUIDE.md](LOGGING_GUIDE.md) | 日志指南 | 统一日志系统使用说明 |
| [DYNAMIC_DATA_VERIFICATION.md](DYNAMIC_DATA_VERIFICATION.md) | 数据验证 | 动态数据收集验证 |
| [VISUALIZATION_GUIDE.md](../VISUALIZATION_GUIDE.md) | 可视化指南 | 所有可视化输出完整说明（13类可视化） |
| [visual_output/VISUALIZATION_COMPLETE_GUIDE.md](../visual_output/VISUALIZATION_COMPLETE_GUIDE.md) | 可视化分析 | 建议文档vs现有代码对比分析 |

### 8. 学术论文

| 文档 | 定位 | 主要内容 |
|------|------|----------|
| [paper_latex/main.tex](paper_latex/main.tex) | LaTeX论文 | 完整英文论文源码（IEEE格式） |
| [paper_chinese/学术文章_基于模仿学习的动态FJSP重调度.md](paper_chinese/学术文章_基于模仿学习的动态FJSP重调度.md) | 中文论文 | 约2万字中文学术文章 |
| [paper_chinese/论文结构说明.md](paper_chinese/论文结构说明.md) | 论文结构 | 中文论文结构说明 |
| [paper_chinese/补充材料/伪代码.md](paper_chinese/补充材料/伪代码.md) | 伪代码 | 5个核心算法伪代码 |
| [paper_chinese/补充材料/实验配置.md](paper_chinese/补充材料/实验配置.md) | 实验配置 | 硬件/软件环境、超参数 |
| [paper_chinese/补充材料/证明细节.md](paper_chinese/补充材料/证明细节.md) | 证明细节 | 定理详细证明 |

---

## 🎯 按角色推荐阅读路径

### 对于初学者
1. [README.md](README.md) - 了解项目概况
2. [IL/IMPROVEMENTS_V2.md](IL/IMPROVEMENTS_V2.md) - 了解基础改进
3. [IL/README_IL.md](IL/README_IL.md) - 了解代码结构
4. [IL/tests/test_graph.py](IL/tests/test_graph.py) - 运行测试

### 对于研究者
1. [IL/ARCHITECTURE_REFACTORING.md](IL/ARCHITECTURE_REFACTORING.md) - 理解架构设计
2. [IL/IMPROVEMENTS_V3.md](IL/IMPROVEMENTS_V3.md) - 理解博弈论创新
3. [COMPLETE_PROJECT_DOCUMENTATION.md](COMPLETE_PROJECT_DOCUMENTATION.md) - 深入技术细节
4. [paper_chinese/学术文章_基于模仿学习的动态FJSP重调度.md](paper_chinese/学术文章_基于模仿学习的动态FJSP重调度.md) - 阅读学术论文

### 对于开发者
1. [IL/VERIFICATION_REPORT.md](IL/VERIFICATION_REPORT.md) - 了解代码验证
2. [FINAL_BUGFIX_LOG.md](FINAL_BUGFIX_LOG.md) - 了解最新Bug修复
3. [IL/README_IL.md](IL/README_IL.md) - 详细技术文档
4. [IL/core/](IL/core/) - 核心代码实现
5. [PROJECT_REVIEW_AND_FIXES.md](PROJECT_REVIEW_AND_FIXES.md) - 了解已知问题

---

## 📊 文档统计

| 类别 | 数量 | 总字数（估算） |
|------|------|----------------|
| 项目文档 | 4 | 50,000+ |
| IL模块文档 | 8 | 30,000+ |
| 学术论文 | 4 | 40,000+ |
| 补充材料 | 3 | 15,000+ |
| **总计** | **19** | **135,000+** |

---

## 🔍 快速查找

### 查找数学公式
- [COMPLETE_PROJECT_DOCUMENTATION.md - 第2节](COMPLETE_PROJECT_DOCUMENTATION.md#2-核心概念与数学基础)
- [paper_chinese/补充材料/证明细节.md](paper_chinese/补充材料/证明细节.md)
- [TASK_2_COMPLETE.md](TASK_2_COMPLETE.md)

### 查找算法伪代码
- [COMPLETE_PROJECT_DOCUMENTATION.md - 第3-5节](COMPLETE_PROJECT_DOCUMENTATION.md)
- [paper_chinese/补充材料/伪代码.md](paper_chinese/补充材料/伪代码.md)
- [IL/core/*_annotated.py](IL/core/) - 带注释的代码

### 查找实验结果
- [IL/TEST_RESULTS.md](IL/TEST_RESULTS.md)
- [TASK_1_COMPLETE.md](TASK_1_COMPLETE.md)
- [IL/VERIFICATION_REPORT.md](IL/VERIFICATION_REPORT.md)

### 查找Bug修复
- [PROJECT_REVIEW_AND_FIXES.md](PROJECT_REVIEW_AND_FIXES.md)
- [NIGHTLY_EVOLUTION_LOG.md](NIGHTLY_EVOLUTION_LOG.md)
- [IL/VERIFICATION_REPORT.md - 第5节](IL/VERIFICATION_REPORT.md)

---

## 📝 文档维护

**最后更新**: 2026-04-02

**维护说明**:
- 所有文档使用Markdown格式
- 代码文档与代码文件保持同步
- 学术论文独立维护

**更新建议**:
- 代码修改后同步更新相关文档
- 新功能添加对应的文档说明
- 定期审查文档准确性
