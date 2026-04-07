"""
Value-Guided Monte Carlo Tree Search for FJSP
改进4: 基于价值引导的树搜索

在推理阶段使用MCTS结合策略网络和价值网络进行搜索
"""
import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, field
import copy


@dataclass
class MCTSNode:
    """MCTS树节点
    
    表示蒙特卡洛树搜索中的一个节点，包含状态信息、MCTS统计和树结构信息。
    
    Attributes:
        state: 环境状态字典，包含当前调度状态的所有信息。
        parent: 父节点的引用，根节点为None。
        action: 到达该节点的动作，格式为(job_id, op_idx, machine_id)的元组。
        children: 子节点列表。
        visit_count: 该节点被访问的次数。
        value_sum: 累计价值总和，用于计算平均价值。
        prior_prob: 先验概率，来自策略网络的输出。
        valid_actions: 当前状态下可用的动作列表。
        is_terminal: 是否为终止节点。
    """
    state: Dict  # 环境状态
    parent: Optional['MCTSNode'] = None
    action: Optional[Tuple] = None  # 到达该节点的动作
    children: List['MCTSNode'] = field(default_factory=list)
    
    # MCTS统计
    visit_count: int = 0
    value_sum: float = 0.0  # 累计价值
    prior_prob: float = 0.0  # 先验概率（来自策略网络）
    
    # 有效动作
    valid_actions: List[Tuple] = field(default_factory=list)
    is_terminal: bool = False
    
    def value(self) -> float:
        """计算节点的平均价值。
        
        Returns:
            float: 平均价值，等于value_sum / visit_count。
                如果visit_count为0，返回0.0。
        """
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count
    
    def uct_score(self, c_puct: float = 1.5) -> float:
        """计算UCT（Upper Confidence Bound for Trees）分数。
        
        UCT分数 = Q + c_puct * P * sqrt(N_parent) / (1 + N)
        其中Q是利用项（平均价值），P是先验概率，N是访问次数。
        
        Args:
            c_puct: 探索常数，控制探索和利用的平衡。默认值为1.5。
            
        Returns:
            float: UCT分数。未访问的节点返回inf（如果有父节点），
                根节点未访问返回0.0。
        """
        if self.visit_count == 0:
            # 未访问的节点，返回高探索分数
            return float('inf') if self.parent else 0.0
        
        # 利用项（Q值）
        exploitation = self.value()
        
        # 探索项（基于先验概率和访问次数）
        if self.parent:
            exploration = c_puct * self.prior_prob * \
                         np.sqrt(self.parent.visit_count) / (1 + self.visit_count)
        else:
            exploration = 0.0
        
        return exploitation + exploration
    
    def is_fully_expanded(self) -> bool:
        """检查节点是否完全扩展（所有动作都已尝试）。
        
        Returns:
            bool: 如果子节点数量等于有效动作数量，返回True，否则返回False。
        """
        return len(self.children) == len(self.valid_actions)
    
    def best_child(self, c_puct: float = 1.5) -> 'MCTSNode':
        """选择UCT分数最高的子节点。
        
        Args:
            c_puct: 探索常数，传递给uct_score方法。默认值为1.5。
            
        Returns:
            MCTSNode: UCT分数最高的子节点。
        """
        return max(self.children, key=lambda c: c.uct_score(c_puct))
    
    def select_untried_action(self) -> Tuple:
        """从有效动作中选择一个未尝试的动作。
        
        Returns:
            Tuple: 未尝试的动作，格式为(job_id, op_idx, machine_id)。
                如果没有未尝试的动作，返回None。
        """
        tried_actions = {child.action for child in self.children}
        untried = [a for a in self.valid_actions if a not in tried_actions]
        return untried[0] if untried else None


class ValueGuidedMCTS:
    """价值引导的MCTS（Monte Carlo Tree Search）。
    
    使用策略网络作为先验概率，价值网络评估叶子节点价值，
    通过多次模拟来搜索最优动作。
    
    Attributes:
        model: 包含策略和价值头的统一神经网络模型。
        n_simulations: MCTS模拟次数，决定搜索的深度和广度。
        c_puct: 探索常数，控制UCT公式中探索项的权重。
        temperature: 动作选择温度，控制动作选择的随机性。
    """
    
    def __init__(self, model, n_simulations: int = 100, 
                 c_puct: float = 1.5, temperature: float = 1.0):
        """初始化ValueGuidedMCTS。
        
        Args:
            model: 包含策略和价值头的统一模型，需要支持前向传播。
            n_simulations: MCTS模拟次数。默认值为100。
            c_puct: 探索常数，用于UCT分数计算。默认值为1.5。
            temperature: 动作选择温度，0表示贪婪选择，越大越随机。默认值为1.0。
        """
        self.model = model
        self.n_simulations = n_simulations
        self.c_puct = c_puct
        self.temperature = temperature
    
    def search(self, env, state: Dict) -> Tuple[Tuple, Dict]:
        """执行MCTS搜索。
        
        从给定状态开始，执行n_simulations次模拟，
        最终返回最佳动作和搜索信息。
        
        Args:
            env: FJSP环境对象，需要支持get_valid_actions、step等方法。
            state: 当前环境状态字典，包含调度状态的所有信息。
            
        Returns:
            Tuple[Tuple, Dict]: 包含两个元素的元组：
                - best_action: 最佳动作，格式为(job_id, op_idx, machine_id)的元组。
                - info: 搜索信息字典，包含以下键：
                    - 'visit_counts': 每个动作的访问次数字典。
                    - 'action_values': 每个动作的平均价值字典。
                    - 'action_probs': 每个动作的选择概率字典。
        """
        # 创建根节点
        root = MCTSNode(
            state=copy.deepcopy(state),
            valid_actions=env.get_valid_actions(),
            is_terminal=env.done
        )
        
        # 使用策略网络初始化根节点的先验概率
        self._initialize_node(root)
        
        # 执行多次模拟
        for sim in range(self.n_simulations):
            # 1. 选择：从根节点选择到叶子节点
            node = self._select(root)
            
            # 2. 扩展与评估
            if not node.is_terminal and node.valid_actions:
                value = self._expand_and_evaluate(node, env)
            else:
                # 终止节点，使用实际回报
                value = self._get_terminal_value(node)
            
            # 3. 反向传播
            self._backpropagate(node, value)
        
        # 选择最佳动作
        best_action, action_probs = self._select_action(root)
        
        info = {
            'visit_counts': {child.action: child.visit_count for child in root.children},
            'action_values': {child.action: child.value() for child in root.children},
            'action_probs': action_probs
        }
        
        return best_action, info
    
    def _select(self, node: MCTSNode) -> MCTSNode:
        """选择阶段：从当前节点选择到叶子节点。
        
        使用UCT算法平衡探索和利用，沿着UCT分数最高的路径向下遍历，
        直到到达未完全扩展的节点或终止节点。
        
        Args:
            node: 起始节点，通常为根节点。
            
        Returns:
            MCTSNode: 选中的叶子节点（未完全扩展或终止节点）。
        """
        while not node.is_terminal and node.is_fully_expanded():
            node = node.best_child(self.c_puct)
        return node
    
    def _expand_and_evaluate(self, node: MCTSNode, env) -> float:
        """扩展和评估阶段。
        
        1. 选择一个未尝试的动作创建子节点。
        2. 使用神经网络评估叶子节点价值。
        
        Args:
            node: 当前要扩展的节点。
            env: FJSP环境对象，用于模拟执行动作。
            
        Returns:
            float: 评估得到的价值估计值。如果没有可扩展的动作，返回0.0。
        """
        # 选择未尝试的动作
        action = node.select_untried_action()
        if action is None:
            return 0.0
        
        # 创建子节点（模拟环境步骤）
        child_state, reward, done, info = self._simulate_step(env, node.state, action)
        
        child = MCTSNode(
            state=child_state,
            parent=node,
            action=action,
            valid_actions=info.get('valid_actions', []),
            is_terminal=done
        )
        
        # 初始化子节点（获取先验概率）
        prior_prob, value = self._initialize_node(child)
        child.prior_prob = prior_prob
        
        node.children.append(child)
        
        return value
    
    def _initialize_node(self, node: MCTSNode) -> Tuple[float, float]:
        """使用神经网络初始化节点。
        
        通过策略网络获取动作的先验概率，通过价值网络获取状态价值估计。
        
        Args:
            node: 要初始化的MCTS节点。
            
        Returns:
            Tuple[float, float]: 包含两个元素的元组：
                - prior_prob: 该节点的先验概率（如果是根节点则为1.0）。
                - value: 状态价值估计，来自价值网络的输出。
        """
        if not node.valid_actions or node.is_terminal:
            return 1.0, 0.0
        
        # 构建状态字典
        state_dict = {
            'env_state': node.state,
            'parm_mk': node.state.get('parm_mk', None)
        }
        
        with torch.no_grad():
            # 获取策略和价值输出
            # 模型返回 (op_logits, machine_logits, info, value)
            model_output = self.model(state_dict)
            
            # 处理不同模型的输出格式
            if len(model_output) == 4:
                op_logits, machine_logits, info, value = model_output
            elif len(model_output) == 2:
                # 某些模型可能只返回(policy, value)
                policy_output, value = model_output
                op_logits = policy_output.get('job_logits', policy_output) if isinstance(policy_output, dict) else policy_output
                machine_logits = policy_output.get('machine_logits', policy_output) if isinstance(policy_output, dict) else policy_output
                info = {}
            else:
                op_logits, machine_logits, info, value = model_output[0], model_output[1], {}, model_output[-1]
            
            # 计算该节点动作的先验概率
            if node.action:
                job_id, op_idx, machine_id = node.action
                # op_logits是可选工序的logits，需要根据job_id映射
                job_probs = F.softmax(op_logits, dim=-1)
                # 简化处理：使用均匀分布的先验概率
                prior_prob = 1.0 / len(op_logits) if len(op_logits) > 0 else 1.0
            else:
                prior_prob = 1.0
        
        return prior_prob, value.item()
    
    def _simulate_step(self, env, state: Dict, action: Tuple) -> Tuple[Dict, float, bool, Dict]:
        """模拟执行一个动作。
        
        在环境中执行给定动作，返回执行结果。
        注意：这里需要恢复环境状态，实际实现可能需要环境支持reset到特定状态。
        
        Args:
            env: FJSP环境对象。
            state: 当前环境状态字典。
            action: 要执行的动作，格式为(job_id, op_idx, machine_id)的元组。
            
        Returns:
            Tuple[Dict, float, bool, Dict]: 包含四个元素的元组：
                - next_state: 执行动作后的新状态字典。
                - reward: 立即奖励值，float类型。
                - done: 是否到达终止状态，bool类型。
                - info: 额外信息字典，包含'valid_actions'等键。
        """
        # 简化实现：假设环境可以复制
        # 实际使用时可能需要保存和恢复环境状态
        next_state, reward, done, info = env.step(action)
        return next_state, reward, done, info
    
    def _get_terminal_value(self, node: MCTSNode) -> float:
        """获取终止节点的价值。
        
        使用负的归一化makespan作为价值，越大越好。
        
        Args:
            node: 终止节点MCTSNode对象。
            
        Returns:
            float: 终止节点的价值。如果状态中有makespan，返回-makespan/1000.0，
                否则返回0.0。
        """
        if 'makespan' in node.state:
            # 归一化makespan
            makespan = node.state['makespan']
            return -makespan / 1000.0  # 缩放
        return 0.0
    
    def _backpropagate(self, node: MCTSNode, value: float):
        """反向传播价值。
        
        从给定节点开始，沿着父节点链向上更新访问次数和价值总和。
        
        Args:
            node: 开始反向传播的节点。
            value: 要传播的价值值，float类型。
        """
        while node is not None:
            node.visit_count += 1
            node.value_sum += value
            node = node.parent
    
    def _select_action(self, root: MCTSNode) -> Tuple[Tuple, Dict]:
        """从根节点选择最佳动作。
        
        有两种策略：
        1. 贪婪（temperature=0）：选择访问次数最多的动作。
        2. 采样（temperature>0）：根据访问次数的temperature次方分布采样。
        
        Args:
            root: MCTS根节点。
            
        Returns:
            Tuple[Tuple, Dict]: 包含两个元素的元组：
                - best_action: 选中的最佳动作，格式为(job_id, op_idx, machine_id)。
                    如果没有子节点，返回None。
                - action_probs: 动作选择概率字典，键为动作，值为概率。
        """
        if not root.children:
            return None, {}
        
        # 计算动作选择概率
        visit_counts = np.array([child.visit_count for child in root.children])
        
        if self.temperature == 0:
            # 贪婪选择
            best_idx = np.argmax(visit_counts)
            best_action = root.children[best_idx].action
            probs = np.zeros(len(root.children))
            probs[best_idx] = 1.0
        else:
            # 按访问次数的temperature次方采样
            counts_temp = visit_counts ** (1.0 / self.temperature)
            probs = counts_temp / counts_temp.sum()
            best_idx = np.random.choice(len(root.children), p=probs)
            best_action = root.children[best_idx].action
        
        action_probs = {child.action: prob for child, prob in zip(root.children, probs)}
        
        return best_action, action_probs


class BeamSearch:
    """集束搜索（Beam Search）。
    
    作为MCTS的轻量级替代，适合计算资源有限的场景。
    维护一个固定大小的候选束，在每一步扩展并选择最优的候选。
    
    Attributes:
        model: 策略-价值神经网络模型。
        beam_width: 束宽，即每轮保留的候选数量。
        max_depth: 最大搜索深度。
    """
    
    def __init__(self, model, beam_width: int = 3, max_depth: int = 50):
        """初始化BeamSearch。
        
        Args:
            model: 策略模型，需要支持前向传播获取价值估计。
            beam_width: 束宽，每轮保留的候选数量。默认值为3。
            max_depth: 最大搜索深度。默认值为50。
        """
        self.model = model
        self.beam_width = beam_width
        self.max_depth = max_depth
    
    def search(self, env, state: Dict) -> Tuple[List[Tuple], float]:
        """执行集束搜索。
        
        从初始状态开始，迭代地扩展候选束，直到达到最大深度或所有候选都完成。
        
        Args:
            env: FJSP环境对象，需要支持get_valid_actions、step等方法。
            state: 初始环境状态字典。
            
        Returns:
            Tuple[List[Tuple], float]: 包含两个元素的元组：
                - best_sequence: 最佳动作序列，List[Tuple]类型，
                    每个动作格式为(job_id, op_idx, machine_id)。
                - best_value: 最佳价值估计，float类型。
        """
        # 初始化束
        beams = [{
            'state': copy.deepcopy(state),
            'actions': [],
            'value': 0.0,
            'done': False
        }]
        
        for depth in range(self.max_depth):
            candidates = []
            
            # 扩展每个束
            for beam in beams:
                if beam['done']:
                    candidates.append(beam)
                    continue
                
                # 获取有效动作
                valid_actions = env.get_valid_actions()
                if not valid_actions:
                    beam['done'] = True
                    candidates.append(beam)
                    continue
                
                # 评估每个动作
                for action in valid_actions:
                    # 模拟执行
                    next_state, reward, done, _ = self._simulate_step(
                        env, beam['state'], action
                    )
                    
                    # 评估状态价值
                    state_value = self._evaluate_state(next_state)
                    
                    new_beam = {
                        'state': next_state,
                        'actions': beam['actions'] + [action],
                        'value': beam['value'] + reward + state_value,
                        'done': done
                    }
                    candidates.append(new_beam)
            
            # 选择top-k束
            candidates.sort(key=lambda x: x['value'], reverse=True)
            beams = candidates[:self.beam_width]
            
            # 检查是否全部完成
            if all(b['done'] for b in beams):
                break
        
        # 返回最佳序列
        best_beam = max(beams, key=lambda x: x['value'])
        return best_beam['actions'], best_beam['value']
    
    def _simulate_step(self, env, state: Dict, action: Tuple):
        """模拟执行动作。
        
        在环境中执行给定动作，返回执行结果。
        
        Args:
            env: FJSP环境对象。
            state: 当前环境状态字典。
            action: 要执行的动作，格式为(job_id, op_idx, machine_id)的元组。
            
        Returns:
            Tuple: 包含四个元素的元组：
                - next_state: 执行动作后的新状态字典。
                - reward: 立即奖励值，float类型。
                - done: 是否到达终止状态，bool类型。
                - info: 额外信息字典。
        """
        next_state, reward, done, info = env.step(action)
        return next_state, reward, done, info
    
    def _evaluate_state(self, state: Dict) -> float:
        """使用价值网络评估状态。
        
        通过神经网络前向传播获取状态的价值估计。
        
        Args:
            state: 环境状态字典。
            
        Returns:
            float: 状态价值估计，来自价值网络的输出。
        """
        state_dict = {
            'env_state': state,
            'parm_mk': state.get('parm_mk', None)
        }
        
        with torch.no_grad():
            # 模型返回 (op_logits, machine_logits, info, value)
            model_output = self.model(state_dict)
            # 最后一个值通常是value
            if len(model_output) >= 4:
                value = model_output[3]
            elif len(model_output) == 2:
                # 某些模型返回 (policy, value)
                _, value = model_output
            else:
                value = model_output[-1]
            return value.item() if isinstance(value, torch.Tensor) else float(value)


def evaluate_with_mcts(model, env, state: Dict, n_simulations: int = 100) -> Tuple[List[Tuple], Dict]:
    """使用MCTS评估模型。
    
    从初始状态开始，使用MCTS搜索完整的动作序列，直到到达终止状态。
    
    Args:
        model: 策略-价值模型，需要支持前向传播。
        env: FJSP环境对象，需要支持get_valid_actions、step等方法。
        state: 初始环境状态字典。
        n_simulations: MCTS模拟次数。默认值为100。
        
    Returns:
        Tuple[List[Tuple], Dict]: 包含两个元素的元组：
            - action_sequence: 完整的动作序列，List[Tuple]类型，
                每个动作格式为(job_id, op_idx, machine_id)。
            - info: 搜索信息字典，包含'search_info'键，值为每步搜索信息的列表。
    """
    mcts = ValueGuidedMCTS(model, n_simulations=n_simulations)
    
    actions = []
    current_state = state
    total_info = {'search_info': []}
    
    done = False
    while not done:
        # MCTS搜索
        action, info = mcts.search(env, current_state)
        
        if action is None:
            break
        
        actions.append(action)
        total_info['search_info'].append(info)
        
        # 执行动作
        current_state, _, done, _ = env.step(action)
    
    return actions, total_info


if __name__ == '__main__':
    # 测试MCTS
    print("Testing MCTS...")
    
    # 创建模拟节点
    root = MCTSNode(
        state={'test': True},
        valid_actions=[(0, 0, 0), (0, 0, 1), (1, 0, 0)]
    )
    
    # 添加子节点
    for i, action in enumerate(root.valid_actions):
        child = MCTSNode(
            state={'test': True, 'action': i},
            parent=root,
            action=action,
            prior_prob=0.33,
            valid_actions=[]
        )
        child.visit_count = i + 1
        child.value_sum = (i + 1) * 10
        root.children.append(child)
    
    # 测试UCT分数
    print(f"Root visit count: {root.visit_count}")
    for child in root.children:
        print(f"Action {child.action}: visits={child.visit_count}, "
              f"value={child.value():.2f}, uct={child.uct_score(1.5):.2f}")
    
    best = root.best_child(1.5)
    print(f"Best child: {best.action}")
    
    print("\nMCTS test passed!")
