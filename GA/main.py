import argparse
import numpy as np
import new_Multer


def parse_fjs_to_params(args):
    """
    纯粹解析 fjs/txt 文件，并输出 new_Multer.ga 所需的所有参数。
    所有超参数通过 args 传入。
    """
    with open(args.file_path, 'r') as f:
        lines = f.readlines()

    parsed_data = []
    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue
        parsed_data.append([float(x) if '.' in x else int(x) for x in parts])

    # 1. 提取头部基础信息
    header = parsed_data[0]
    job_num = int(header[0])
    machine_num = int(header[1])

    Tmachine_list = []
    Tmachinetime_list = []
    lenth = []  # tdx: 每个工序的可选机器数量
    start = []  # tom: 可选机器列表的累加索引
    machines = []  # 每个工件的总工序数
    work = []  # 一维数组，记录每道工序属于哪个 job (0-based)

    max_width = 0  # 记录最宽的数组长度，用于对齐 Numpy 矩阵

    # 2. 逐行解析工件与工序信息
    for i in range(job_num):
        job_data = parsed_data[i + 1]
        num_ops = int(job_data[0])
        machines.append(num_ops)

        idx = 1
        mac_flat = []
        mact_flat = []
        op_lengths = []
        op_starts = []
        current_start = 0

        for j in range(num_ops):
            num_options = int(job_data[idx])
            op_lengths.append(num_options)
            idx += 1

            for _ in range(num_options):
                mac_flat.append(int(job_data[idx]))
                mact_flat.append(float(job_data[idx + 1]))
                idx += 2

            current_start += num_options
            op_starts.append(current_start)
            work.append(i)

        lenth.append(op_lengths)
        start.append(op_starts)
        Tmachine_list.append(mac_flat)
        Tmachinetime_list.append(mact_flat)
        max_width = max(max_width, len(mac_flat))

    # 3. 构造 parm_mk (严格对齐原来的矩阵形状)
    Tmachine = np.zeros((job_num, max_width))
    Tmachinetime = np.zeros((job_num, max_width))
    for i in range(job_num):
        s = len(Tmachine_list[i])
        Tmachine[i, :s] = Tmachine_list[i]
        Tmachinetime[i, :s] = Tmachinetime_list[i]

    parm_mk = [Tmachine, Tmachinetime, machines, work, start, lenth]

    # 4. 根据 Parser 构造剩余参数
    # parm_ga: [迭代次数, 种群规模, 交叉概率, 变异概率, 子种群数, 交换次数]
    parm_ga = [
        args.iterations,
        args.pop_size,
        args.crossover_prob,
        args.mutation_prob,
        args.subpopulations,
        args.exchange_iterations
    ]

    # parm_fj: [工件数, 机器数, 全局选择率, 局部选择率]
    parm_fj = [job_num, machine_num, args.global_select, args.local_select]

    # 用户指定的定值参数
    batch_sizes = [args.default_batch_size] * job_num
    priority = [args.default_priority] * job_num
    weight = args.weight
    step = machines.copy()  # step 就是每个工件的总工序数
    exchange_ratio = args.exchange_ratio

    return parm_ga, parm_mk, parm_fj, batch_sizes, priority, weight, step, exchange_ratio


# =========== 调用示例 ===========
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FJSP GA Parameter Configuration")

    # 文件路径
    parser.add_argument("--file_path", type=str, default=r"..\FJSP\Brandimarte\mk03.fjs",
                        help="FJSP 实例文件路径")

    # parm_ga 遗传算法超参数
    parser.add_argument("--iterations", type=int, default=2, help="迭代次数")
    parser.add_argument("--pop_size", type=int, default=10, help="种群规模")
    parser.add_argument("--crossover_prob", type=float, default=0.9, help="交叉概率")
    parser.add_argument("--mutation_prob", type=float, default=0.4, help="变异概率")
    parser.add_argument("--subpopulations", type=int, default=5, help="子种群数量 (岛屿模型)")
    parser.add_argument("--exchange_iterations", type=int, default=3, help="子群交换次数")

    # parm_fj 选择策略参数
    parser.add_argument("--global_select", type=float, default=0.4, help="全局选择率")
    parser.add_argument("--local_select", type=float, default=0.3, help="局部选择率")

    # 其他业务逻辑参数
    parser.add_argument("--default_batch_size", type=int, default=1, help="默认所有工件的批量大小")
    parser.add_argument("--default_priority", type=int, default=0, help="默认所有工件的优先级")
    parser.add_argument("--weight", type=float, default=1.0, help="多目标权重计算的 weight 参数")
    parser.add_argument("--exchange_ratio", type=float, default=0.2, help="子群交换比例")

    # 解析命令行参数
    args = parser.parse_args()

    parm_ga, parm_mk, parm_fj, batch_sizes, priority, weight, step, exchange_ratio = parse_fjs_to_params(args)

    job, machine, machine_time, all_best, best_ct = new_Multer.ga(
        parm_ga,
        parm_mk,
        parm_fj,
        batch_sizes,
        priority,
        weight,
        step,
        exchange_ratio
    )

    print(f"算法运行结束，最优完工时间为: {best_ct}")