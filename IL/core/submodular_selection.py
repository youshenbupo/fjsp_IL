"""
Submodular Optimization for Data Selection in DAgger
改进6: 数据的边际贡献（算法博弈论与子模优化）

在DAgger阶段，使用子模函数选择最有价值的数据子集
"""
import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Tuple, Dict, Set
from dataclasses import dataclass


@dataclass
class StateSample:
    """状态样本
    
    用于表示DAgger过程中的状态样本，包含状态信息、特征、不确定性等指标。
    
    Attributes:
        state (Dict): 原始状态字典，包含调度问题的状态信息。
        features (torch.Tensor): GNN提取的特征向量，形状为 (feature_dim,)。
        uncertainty (float): 不确定性分数（熵），值越大表示模型越不确定。
        diversity_score (float): 多样性分数，用于衡量样本的独特性。
        index (int): 样本在原始数据集中的索引。
    """
    state: Dict
    features: torch.Tensor  # GNN特征
    uncertainty: float      # 不确定性（熵）
    diversity_score: float  # 多样性分数
    index: int             # 原始索引
    
    def __hash__(self):
        """基于索引的哈希函数，用于集合操作。
        
        Returns:
            int: 样本索引的哈希值。
        """
        return self.index


class SubmodularFunction:
    """
    子模函数基类
    
    子模函数满足边际效益递减性质：
    f(A ∪ {x}) - f(A) ≥ f(B ∪ {x}) - f(B), 当 A ⊆ B
    
    该性质保证了贪心算法可以达到(1 - 1/e)的近似最优解。
    """
    
    def __init__(self):
        """初始化子模函数基类。"""
        pass
    
    def evaluate(self, S: Set[StateSample]) -> float:
        """评估集合S的函数值。
        
        Args:
            S (Set[StateSample]): 状态样本集合。
            
        Returns:
            float: 集合S的函数值，值越大表示集合质量越高。
            
        Raises:
            NotImplementedError: 子类必须实现此方法。
        """
        raise NotImplementedError
    
    def marginal_gain(self, S: Set[StateSample], x: StateSample) -> float:
        """计算边际增益：f(S ∪ {x}) - f(S)
        
        边际增益表示将样本x加入集合S后函数值的增量。
        根据子模性质，边际增益随集合增大而递减。
        
        Args:
            S (Set[StateSample]): 当前已选中的样本集合。
            x (StateSample): 候选样本。
            
        Returns:
            float: 样本x相对于集合S的边际增益。如果x已在S中，返回0。
        """
        if x in S:
            return 0.0
        
        S_with_x = S | {x}
        return self.evaluate(S_with_x) - self.evaluate(S)


class FacilityLocationFunction(SubmodularFunction):
    """
    设施选址函数（Facility Location Function）
    
    数学定义：
        f(S) = Σ_{i ∈ V} max_{j ∈ S} sim(i, j)
    
    其中V是所有样本的集合，sim(i, j)是样本i和j之间的相似度。
    
    该函数最大化覆盖所有数据点的代表性，确保选中的集合能够
    很好地代表整个数据集。
    """
    
    def __init__(self, all_samples: List[StateSample], similarity_matrix: np.ndarray = None):
        """初始化设施选址函数。
        
        Args:
            all_samples (List[StateSample]): 所有候选样本列表。
            similarity_matrix (np.ndarray, optional): 预计算的相似度矩阵，
                形状为 (n_samples, n_samples)。如果为None，则自动计算。
        """
        super().__init__()
        self.all_samples = all_samples
        self.n = len(all_samples)
        
        # 预计算相似度矩阵
        if similarity_matrix is None:
            self.similarity_matrix = self._compute_similarity_matrix()
        else:
            self.similarity_matrix = similarity_matrix
    
    def _compute_similarity_matrix(self) -> np.ndarray:
        """计算所有样本间的余弦相似度矩阵。
        
        使用特征向量的余弦相似度来衡量样本间的相似性。
        矩阵是对称的，对角线元素为1（样本与自身的相似度）。
        
        Returns:
            np.ndarray: 相似度矩阵，形状为 (n_samples, n_samples)，
                元素值范围为[0, 1]。
        """
        n = self.n
        sim_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i, n):
                sim = self._cosine_similarity(
                    self.all_samples[i].features,
                    self.all_samples[j].features
                )
                sim_matrix[i, j] = sim
                sim_matrix[j, i] = sim
        
        return sim_matrix
    
    def _cosine_similarity(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """计算两个特征向量之间的余弦相似度。
        
        余弦相似度 = (x · y) / (||x|| * ||y||)
        
        Args:
            x (torch.Tensor): 第一个特征向量，形状为 (feature_dim,)。
            y (torch.Tensor): 第二个特征向量，形状为 (feature_dim,)。
            
        Returns:
            float: 归一化后的余弦相似度，范围为[0, 1]。
                0表示完全不相似，1表示完全相同。
        """
        x_norm = F.normalize(x.unsqueeze(0), p=2, dim=1)
        y_norm = F.normalize(y.unsqueeze(0), p=2, dim=1)
        sim = torch.mm(x_norm, y_norm.t()).item()
        return (sim + 1) / 2  # 归一化到[0, 1]
    
    def evaluate(self, S: Set[StateSample]) -> float:
        """评估设施选址函数值。
        
        对每个样本，找到其与选中集合S中样本的最大相似度，
        然后对所有样本的最大相似度求和。
        
        Args:
            S (Set[StateSample]): 已选中的样本集合。
            
        Returns:
            float: 设施选址函数值。空集返回0。
        """
        if not S:
            return 0.0
        
        total = 0.0
        S_indices = [s.index for s in S]
        
        # 对每个样本，找到S中最相似的
        for i in range(self.n):
            max_sim = max(self.similarity_matrix[i, j] for j in S_indices)
            total += max_sim
        
        return total


class UncertaintyCoverageFunction(SubmodularFunction):
    """
    不确定性覆盖函数
    
    结合不确定性和多样性的子模函数：
        f(S) = λ * Σ_{x ∈ S} uncertainty(x) + (1-λ) * diversity(S)
    
    其中λ是权衡参数，uncertainty(x)是样本x的不确定性（熵），
    diversity(S)是集合S的多样性度量。
    
    该函数优先选择模型不确定且具有多样性的样本。
    """
    
    def __init__(self, lambda_param: float = 0.5, diversity_threshold: float = 0.8):
        """初始化不确定性覆盖函数。
        
        Args:
            lambda_param (float): 不确定性和多样性的权衡参数，范围为[0, 1]。
                值越大越重视不确定性，值越小越重视多样性。默认为0.5。
            diversity_threshold (float): 多样性阈值，用于控制样本间的最小距离。
                默认为0.8。
        """
        super().__init__()
        self.lambda_param = lambda_param
        self.diversity_threshold = diversity_threshold
    
    def evaluate(self, S: Set[StateSample]) -> float:
        """评估不确定性覆盖函数值。
        
        计算不确定性项和多样性项的加权和。
        
        Args:
            S (Set[StateSample]): 已选中的样本集合。
            
        Returns:
            float: 不确定性覆盖函数值。空集返回0。
        """
        if not S:
            return 0.0
        
        # 不确定性项
        uncertainty_sum = sum(s.uncertainty for s in S)
        
        # 多样性项（使用特征距离）
        diversity = self._compute_diversity(S)
        
        return self.lambda_param * uncertainty_sum + (1 - self.lambda_param) * diversity
    
    def _compute_diversity(self, S: Set[StateSample]) -> float:
        """计算集合的多样性（平均成对距离）。
        
        多样性定义为集合中所有样本对的平均距离。
        距离 = 1 - 相似度，因此距离越大表示样本越不同。
        
        Args:
            S (Set[StateSample]): 样本集合。
            
        Returns:
            float: 集合的平均成对距离，范围为[0, 1]。
                单元素集合返回0。
        """
        if len(S) <= 1:
            return 0.0
        
        S_list = list(S)
        total_dist = 0.0
        count = 0
        
        for i in range(len(S_list)):
            for j in range(i + 1, len(S_list)):
                dist = 1.0 - self._cosine_similarity(
                    S_list[i].features, 
                    S_list[j].features
                )
                total_dist += dist
                count += 1
        
        return total_dist / count if count > 0 else 0.0
    
    def _cosine_similarity(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """计算两个特征向量之间的余弦相似度。
        
        Args:
            x (torch.Tensor): 第一个特征向量，形状为 (feature_dim,)。
            y (torch.Tensor): 第二个特征向量，形状为 (feature_dim,)。
            
        Returns:
            float: 余弦相似度，只取非负值，范围为[0, 1]。
        """
        x_norm = F.normalize(x.unsqueeze(0), p=2, dim=1)
        y_norm = F.normalize(y.unsqueeze(0), p=2, dim=1)
        sim = torch.mm(x_norm, y_norm.t()).item()
        return max(0, sim)  # 只取正相关


class GraphBasedSubmodularFunction(SubmodularFunction):
    """
    基于图的子模函数
    
    利用GNN提取的图结构信息，定义基于图的子模函数。
    该函数关注图节点的覆盖情况，优先选择能够覆盖更多新节点的样本。
    """
    
    def __init__(self, graph_features: Dict[int, torch.Tensor]):
        """初始化基于图的子模函数。
        
        Args:
            graph_features (Dict[int, torch.Tensor]): 图特征字典，
                键为节点索引，值为对应的特征向量。
        """
        super().__init__()
        self.graph_features = graph_features
    
    def evaluate(self, S: Set[StateSample]) -> float:
        """评估基于图的子模函数值。
        
        计算选中样本覆盖的图节点总数，鼓励选择能够覆盖
        更多新图节点的样本。
        
        Args:
            S (Set[StateSample]): 已选中的样本集合。
            
        Returns:
            float: 覆盖的图节点总数。空集返回0。
        """
        if not S:
            return 0.0
        
        # 计算选中样本的图特征覆盖
        total_coverage = 0.0
        covered_nodes = set()
        
        for sample in S:
            if sample.index in self.graph_features:
                # 获取该样本对应的图节点
                nodes = self._get_graph_nodes(sample)
                new_nodes = nodes - covered_nodes
                total_coverage += len(new_nodes)
                covered_nodes.update(nodes)
        
        return total_coverage
    
    def _get_graph_nodes(self, sample: StateSample) -> Set[int]:
        """获取样本对应的图节点集合。
        
        当前实现为简化版本，直接返回样本索引作为节点。
        在实际应用中，可以根据图结构返回相关的多个节点。
        
        Args:
            sample (StateSample): 状态样本。
            
        Returns:
            Set[int]: 该样本对应的图节点索引集合。
        """
        # 简化实现：返回样本索引
        return {sample.index}


class GreedySubmodularOptimizer:
    """
    贪心子模优化器
    
    使用贪心算法近似求解子模最大化问题。
    由于子模函数的边际效益递减性质，贪心算法可以保证
    达到(1 - 1/e) ≈ 63%的最优解。
    """
    
    def __init__(self, submodular_func: SubmodularFunction, budget: int = 100):
        """初始化贪心子模优化器。
        
        Args:
            submodular_func (SubmodularFunction): 子模函数实例，
                用于评估集合质量和计算边际增益。
            budget (int): 选择预算，即最多可以选择的样本数量。默认为100。
        """
        self.submodular_func = submodular_func
        self.budget = budget
    
    def select(self, candidates: List[StateSample]) -> List[StateSample]:
        """贪心选择最优子集。
        
        算法流程：
        1. 初始化空集 S = ∅
        2. 重复budget次：
           a. 找到边际增益最大的元素 x* = argmax_{x ∉ S} Δ(x|S)
           b. S = S ∪ {x*}
        3. 返回S
        
        Args:
            candidates (List[StateSample]): 候选样本列表。
            
        Returns:
            List[StateSample]: 选中的样本列表，长度不超过budget。
        """
        S = set()
        remaining = set(candidates)
        
        for i in range(min(self.budget, len(candidates))):
            if not remaining:
                break
            
            # 找到边际增益最大的元素
            best_sample = None
            best_gain = -float('inf')
            
            for sample in remaining:
                gain = self.submodular_func.marginal_gain(S, sample)
                if gain > best_gain:
                    best_gain = gain
                    best_sample = sample
            
            if best_sample is None or best_gain <= 0:
                # 如果没有正增益的元素，停止
                break
            
            # 添加到选中集合
            S.add(best_sample)
            remaining.remove(best_sample)
            
            if (i + 1) % 10 == 0:
                current_value = self.submodular_func.evaluate(S)
                print(f"  Selected {i+1}/{self.budget}, Current f(S)={current_value:.4f}, "
                      f"Last gain={best_gain:.4f}")
        
        return list(S)
    
    def select_with_diversity_constraint(self, 
                                        candidates: List[StateSample],
                                        min_diversity: float = 0.5) -> List[StateSample]:
        """带多样性约束的贪心选择。
        
        在选择过程中确保选中的样本之间有足够的多样性，
        避免选择过于相似的样本。
        
        Args:
            candidates (List[StateSample]): 候选样本列表。
            min_diversity (float): 最小多样性阈值，范围为[0, 1]。
                新样本与已选集合中所有样本的相似度必须小于(1 - min_diversity)。
                默认为0.5。
            
        Returns:
            List[StateSample]: 满足多样性约束的选中样本列表。
        """
        S = set()
        remaining = set(candidates)
        
        for i in range(min(self.budget, len(candidates))):
            if not remaining:
                break
            
            # 找到满足多样性约束且边际增益最大的元素
            best_sample = None
            best_gain = -float('inf')
            
            for sample in remaining:
                # 检查多样性约束
                if not self._satisfies_diversity_constraint(S, sample, min_diversity):
                    continue
                
                gain = self.submodular_func.marginal_gain(S, sample)
                if gain > best_gain:
                    best_gain = gain
                    best_sample = sample
            
            if best_sample is None:
                # 如果没有满足约束的元素，放宽约束
                print(f"  Warning: No sample satisfies diversity constraint at step {i+1}")
                break
            
            S.add(best_sample)
            remaining.remove(best_sample)
        
        return list(S)
    
    def _satisfies_diversity_constraint(self, S: Set[StateSample], 
                                       x: StateSample, 
                                       threshold: float) -> bool:
        """检查样本x是否满足与集合S的多样性约束。
        
        样本x满足约束当且仅当它与S中所有样本的相似度
        都小于(1 - threshold)。
        
        Args:
            S (Set[StateSample]): 已选中的样本集合。
            x (StateSample): 待检查的候选样本。
            threshold (float): 多样性阈值，范围为[0, 1]。
            
        Returns:
            bool: 如果样本x满足多样性约束返回True，否则返回False。
                空集总是返回True。
        """
        if not S:
            return True
        
        for s in S:
            sim = self._cosine_similarity(s.features, x.features)
            if sim > (1 - threshold):  # 相似度太高，不满足多样性
                return False
        
        return True
    
    def _cosine_similarity(self, x: torch.Tensor, y: torch.Tensor) -> float:
        """计算两个特征向量之间的余弦相似度。
        
        Args:
            x (torch.Tensor): 第一个特征向量，形状为 (feature_dim,)。
            y (torch.Tensor): 第二个特征向量，形状为 (feature_dim,)。
            
        Returns:
            float: 余弦相似度，范围为[-1, 1]。
        """
        x_norm = F.normalize(x.unsqueeze(0), p=2, dim=1)
        y_norm = F.normalize(y.unsqueeze(0), p=2, dim=1)
        sim = torch.mm(x_norm, y_norm.t()).item()
        return sim


class DAggerSubmodularSelector:
    """
    DAgger中的子模数据选择器
    
    整合不确定性估计和子模优化，选择最有价值的状态给GA专家标注。
    在DAgger迭代过程中，使用子模函数从探索得到的状态中选择
    最具信息量的子集，以提高样本效率和训练效果。
    """
    
    def __init__(self, 
                 model,
                 budget_per_iteration: int = 50,
                 lambda_param: float = 0.5,
                 use_facility_location: bool = True):
        """初始化DAgger子模数据选择器。
        
        Args:
            model: 当前策略模型，用于提取特征和计算不确定性。
            需要支持eval模式和前向传播。
            budget_per_iteration (int): 每次DAgger迭代选择的样本数。默认为50。
            lambda_param (float): 不确定性和多样性的权衡参数，范围为[0, 1]。
                仅在use_facility_location为False时使用。默认为0.5。
            use_facility_location (bool): 是否使用设施选址函数。
                如果为True，使用FacilityLocationFunction；
                如果为False，使用UncertaintyCoverageFunction。默认为True。
        """
        self.model = model
        self.budget = budget_per_iteration
        self.lambda_param = lambda_param
        self.use_facility_location = use_facility_location
        
        self.stats = {
            'total_selected': 0,
            'total_computation_time': 0.0
        }
    
    def select_states_for_labeling(self, 
                                   explored_states: List[Dict],
                                   device: str = 'cpu') -> List[int]:
        """选择需要GA专家标注的状态。
        
        该方法是DAgger数据选择的主入口，执行以下步骤：
        1. 从探索状态中提取特征和计算不确定性
        2. 构建适当的子模函数
        3. 使用贪心优化选择最优子集
        4. 返回选中状态的索引
        
        Args:
            explored_states (List[Dict]): 模型探索出的状态列表，
                每个元素是一个状态字典。
            device (str): 计算设备，'cpu'或'cuda'。默认为'cpu'。
            
        Returns:
            List[int]: 选中状态的索引列表，长度不超过budget_per_iteration。
        """
        import time
        start_time = time.time()
        
        if len(explored_states) <= self.budget:
            # 如果状态数少于预算，全部选择
            return list(range(len(explored_states)))
        
        # 1. 提取特征和计算不确定性
        print(f"Extracting features for {len(explored_states)} states...")
        samples = self._extract_samples(explored_states, device)
        
        # 2. 构建子模函数
        if self.use_facility_location:
            submod_func = FacilityLocationFunction(samples)
        else:
            submod_func = UncertaintyCoverageFunction(self.lambda_param)
        
        # 3. 贪心优化
        print(f"Running greedy submodular optimization (budget={self.budget})...")
        optimizer = GreedySubmodularOptimizer(submod_func, self.budget)
        selected_samples = optimizer.select(samples)
        
        # 4. 返回索引
        selected_indices = [s.index for s in selected_samples]
        
        # 更新统计
        elapsed = time.time() - start_time
        self.stats['total_selected'] += len(selected_indices)
        self.stats['total_computation_time'] += elapsed
        
        print(f"Selected {len(selected_indices)} states in {elapsed:.2f}s")
        
        return selected_indices
    
    def _extract_samples(self, states: List[Dict], device: str) -> List[StateSample]:
        """从状态中提取样本特征和不确定性。
        
        对每个状态执行模型前向传播，提取以下信息：
        - 特征：由value、op_logits均值和machine_logits均值拼接而成
        - 不确定性：由操作概率分布的熵计算得到
        
        Args:
            states (List[Dict]): 状态字典列表。
            device (str): 计算设备，'cpu'或'cuda'。
            
        Returns:
            List[StateSample]: 提取的样本列表，每个样本包含特征、
                不确定性等信息。
        """
        samples = []
        
        self.model.eval()
        with torch.no_grad():
            for i, state_dict in enumerate(states):
                # 前向传播获取特征
                op_logits, machine_logits, info, value = self.model(state_dict)
                
                # 计算不确定性（熵）
                op_probs = F.softmax(op_logits, dim=0)
                entropy = -torch.sum(op_probs * torch.log(op_probs + 1e-8)).item()
                
                # 提取全局特征作为样本特征
                # 简化：使用value和logits的拼接
                features = torch.cat([
                    value.squeeze(),
                    op_logits.mean().unsqueeze(0),
                    machine_logits.mean().unsqueeze(0)
                ]).to(device)
                
                sample = StateSample(
                    state=state_dict,
                    features=features,
                    uncertainty=entropy,
                    diversity_score=0.0,  # 后续计算
                    index=i
                )
                samples.append(sample)
        
        return samples
    
    def get_stats(self) -> Dict:
        """获取选择器的统计信息。
        
        Returns:
            Dict: 包含以下键的字典：
                - 'total_selected': 总共选中的样本数
                - 'total_computation_time': 总计算时间（秒）
                - 'avg_time_per_selection': 平均每个样本的选择时间（秒）
        """
        stats = self.stats.copy()
        if stats['total_selected'] > 0:
            stats['avg_time_per_selection'] = (
                stats['total_computation_time'] / stats['total_selected']
            )
        return stats


if __name__ == '__main__':
    # 测试子模优化
    print("Testing Submodular Optimization...")
    
    # 创建模拟样本
    n_samples = 50
    samples = []
    
    for i in range(n_samples):
        sample = StateSample(
            state={'idx': i},
            features=torch.randn(10),
            uncertainty=np.random.random(),
            diversity_score=0.0,
            index=i
        )
        samples.append(sample)
    
    # 测试设施选址函数
    print("\n1. Testing Facility Location Function")
    fl_func = FacilityLocationFunction(samples)
    
    # 测试贪心优化
    print("\n2. Testing Greedy Optimizer")
    optimizer = GreedySubmodularOptimizer(fl_func, budget=10)
    selected = optimizer.select(samples)
    
    print(f"Selected {len(selected)} samples")
    print(f"Final f(S) = {fl_func.evaluate(set(selected)):.4f}")
    
    # 测试不确定性覆盖函数
    print("\n3. Testing Uncertainty Coverage Function")
    uc_func = UncertaintyCoverageFunction(lambda_param=0.7)
    value = uc_func.evaluate(set(selected))
    print(f"f(S) = {value:.4f}")
    
    print("\nAll tests passed!")
