import numpy as np
import random
import pandas as pd
import pickle
# import svgwrite  # 移除 svgwrite，改用 matplotlib 原生导出

# ==== 强制后端与字体（必须在 import pyplot 之前）====
import os
from datetime import datetime
from typing import Optional

# 无显示环境更稳：强制非交互后端
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches  # 用于绘制图例
import matplotlib.ticker as ticker  # 用于处理坐标轴刻度

# 配置 Matplotlib 以匹配目标 SVG 风格 (Times New Roman)
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Times New Roman']
matplotlib.rcParams['svg.fonttype'] = 'path'  # 关键：将文字转为路径，保证在任何浏览器中显示一致
matplotlib.rcParams["axes.unicode_minus"] = False

from multiprocessing import Process, Queue, Lock, JoinableQueue, Event, Manager
import time as tm
import sys
import psutil
import math


def savefig_no_overwrite(path: str, **savefig_kwargs):
    """
    保存图片，如果 path 已存在，则在文件名后自动加时间戳，避免覆盖。
    """
    dir_name = os.path.dirname(path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)

    final_path = path
    if os.path.exists(final_path):
        base, ext = os.path.splitext(path)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_path = f"{base}_{ts}{ext}"

    plt.savefig(final_path, **savefig_kwargs)
    print(f"Figure saved to: {final_path}")


# 对工件完成次序进行排序，并返回元素在原始列表的排名次序
def list_sort(list):
    # 使用排序后的索引构造排名次序
    sorted_indices = sorted(range(len(list)), key=lambda x: list[x])
    ranks = [0 for i in range(len(list))]
    for rank, index in enumerate(sorted_indices):
        ranks[index] = rank + 1  # 使排名从 1 开始
    return ranks


# 计算优先级与完工次序的乘积
def priority_ranks(priority, ranks):
    k = 0
    if len(priority) == len(ranks):
        for i in range(len(ranks)):
            k = k + priority[i] * ranks[i]
    return k


def hamming_distance(individual1, individual2):
    return sum(1 for i, j in zip(individual1, individual2) if i != j)


def partition_population(population, num_subpopulations):
    # 初始化子群列表
    subpopulations = [[] for _ in range(num_subpopulations)]

    # 计算每个个体之间的汉明距离
    distances = {}
    for i, individual1 in enumerate(population):
        distances[i] = [hamming_distance(individual1, individual2) for individual2 in population]

    # 找到最不相似的个体对
    max_distance_index = max(distances, key=lambda k: max(distances[k]))
    max_distance_individual = population[max_distance_index]

    # 将最不相似的个体放入第一个子群
    subpopulations[0].append(max_distance_individual)

    # 按照与第一个个体的汉明距离将其他个体放入相应子群
    for i in range(len(population)):
        if i != max_distance_index:
            min_distance = min(hamming_distance(population[i], ind) for ind in subpopulations[0])
            min_index = 0
            for j in range(1, num_subpopulations):
                cur_min_distance = min(hamming_distance(population[i], ind) for ind in subpopulations[j])
                if cur_min_distance < min_distance:
                    min_distance = cur_min_distance
                    min_index = j
            subpopulations[min_index].append(population[i])

    # 调整子群中个体数量以保持相同
    target_size = len(population) // num_subpopulations
    for subpopulation in subpopulations:
        while len(subpopulation) < target_size:
            # 找到最不相似的个体对
            max_distance_index = max(distances, key=lambda k: max(distances[k]))
            max_distance_individual = population[max_distance_index]
            subpopulation.append(max_distance_individual)
            distances.pop(max_distance_index)

    return subpopulations


def create_job(parm_fj, parm_mk):
    job_num, machine_num, p1, p2 = parm_fj[0], parm_fj[1], parm_fj[2], parm_fj[3]
    Tmachine, Tmachinetime, machines, work, start, lenth = parm_mk[0], parm_mk[1], parm_mk[2], parm_mk[3], parm_mk[4], \
        parm_mk[5]

    job = np.copy(work)
    np.random.shuffle(job)
    machine, machine_time = [], []  # 初始化矩阵
    a_global = np.zeros((1, machine_num))
    r = np.random.rand()
    for i in range(job_num):
        a_part = np.zeros((1, machine_num))
        for j in range(machines[i]):
            highs = start[i][j]
            lows = start[i][j] - lenth[i][j]
            n_machine = Tmachine[i, lows:highs].tolist()
            n_time = Tmachinetime[i, lows:highs].tolist()
            index_select = []
            if r < p1 or r > 1 - p2:
                for k in range(len(n_machine)):
                    m = int(n_machine[k]) - 1
                    index_select.append(m)
                    t = n_time[k]
                    a_global[0, m] += t  # 全局负荷计算
                    a_part[0, m] += t  # 局部负荷计算

                if r < p1:  # 全局选择
                    select = a_global[:, index_select]
                    idx_select = np.argmin(select[0])
                else:  # 局部选择
                    select = a_part[:, index_select]
                    idx_select = np.argmin(select[0])
                m_select = n_machine[idx_select]
                t_index = n_machine.index(m_select)
                machine.append(m_select)
                machine_time.append(n_time[t_index])
            else:  # 否则随机挑选机器
                index = np.random.randint(0, len(n_time), 1)
                machine.append(n_machine[index[0]])
                machine_time.append(n_time[index[0]])
    return job, machine, machine_time


# 进行数据归一化
def normal_data(data):
    min_val = min(data)
    max_val = max(data)
    if max_val == min_val:
        return [0.0 for _ in data]
    # 归一化公式 (x - min) / (max - min)
    normal_data = [(x - min_val) / (max_val - min_val) for x in data]

    return normal_data


def calculate_fitness(completion_times, priority_score, weight):
    # 计算每代种群的适应度，适应度为最大完工时间的倒数
    fitness_values = []
    # 无量纲化
    # completion_times = normal_data(completion_times)
    # priority_score = normal_data(priority_score)
    for i in range(len(completion_times)):
        # 计算最大完工时间的倒数作为适应度
        # fitness = 1 / completion_times[i]
        fitness = 1 / (weight * completion_times[i] + (1 - weight) * priority_score[i])
        fitness_values.append(fitness)
    return fitness_values


def select(popsize, number, fitness_values, tournament_size=2):
    next_index = []
    
    # 确保选择的数量等于popsize
    half = popsize // 2
    remainder = popsize - half  # 处理奇数情况

    # 锦标赛选择
    for _ in range(half):
        tournament = random.sample(range(number), tournament_size)
        winner = max(tournament, key=lambda x: fitness_values[x])
        next_index.append(winner)

    # 精英选择部分
    elites = sorted(range(number), key=lambda x: fitness_values[x], reverse=True)[:remainder]
    next_index.extend(elites)

    return next_index


def ma_cross(m1, t1, m2, t2):  # 机器均匀交叉
    MC1, MC2, TC1, TC2 = [], [], [], []
    m1, m2 = np.array(m1), np.array(m2)
    for i in range(m1.shape[0]):
        index = np.random.randint(0, 2, 1)[0]
        if (index == 0):  # 为0时继承继承父代的机器选择
            MC1.append(m1[i]), MC2.append(m2[i]), TC1.append(t1[i]), TC2.append(t2[i])
        else:  # 为1时另一个父代的加工机器选择
            MC2.append(m1[i]), MC1.append(m2[i]), TC2.append(t1[i]), TC1.append(t2[i])
    return MC1, TC1, MC2, TC2


def job_cross(chrom_L1, chrom_L2):  # 工序的pox交叉
    num = list(set(chrom_L1))
    np.random.shuffle(num)
    index = np.random.randint(0, len(num), 1)[0]
    jpb_set1 = num[:index + 1]  # 固定不变的工件
    jpb_set2 = num[index + 1:]  # 按顺序读取的工件
    C1, C2 = np.zeros((1, chrom_L1.shape[0])) - 1, np.zeros((1, chrom_L1.shape[0])) - 1
    sig, svg = [], []
    for i in range(chrom_L1.shape[0]):  # 固定位置的工序不变
        ii, iii = 0, 0
        for j in range(len(jpb_set1)):
            if (chrom_L1[i] == jpb_set1[j]):
                C1[0, i] = chrom_L1[i]
            else:
                ii += 1
            if (chrom_L2[i] == jpb_set1[j]):
                C2[0, i] = chrom_L2[i]
            else:
                iii += 1
        if (ii == len(jpb_set1)):
            sig.append(chrom_L1[i])
        if (iii == len(jpb_set1)):
            svg.append(chrom_L2[i])
    signal1, signal2 = 0, 0  # 为-1的地方按顺序添加工序编码
    for i in range(chrom_L1.shape[0]):
        if (C1[0, i] == -1):
            C1[0, i] = svg[signal1]
            signal1 += 1
        if (C2[0, i] == -1):
            C2[0, i] = sig[signal2]
            signal2 += 1
    return C1[0], C2[0]


# 已经修正
def ma_mul(w, m, t, parm_fj, parm_mk):
    job_num = parm_fj[0]
    # 解包参数
    Tmachine, Tmachinetime, machines, work, start, lenth = parm_mk[0], parm_mk[1], parm_mk[2], parm_mk[3], parm_mk[4], \
        parm_mk[5]

    # 随机选择要变异的位置
    total_ops = w.shape[0]
    # 动态调整变异数量，避免越界
    num_mutations = np.random.randint(1, min(6, total_ops + 1), 1)[0]
    mul_indices = set(random.sample(range(total_ops), num_mutations))

    # 当前全局工序索引
    global_op_idx = 0

    # 遍历每一个工件
    for i in range(job_num):
        # 遍历该工件的每一个工序
        for j in range(machines[i]):
            # 如果当前工序在变异列表中
            if global_op_idx in mul_indices:
                # 1. 获取正确的索引范围
                highs = start[i][j]
                lows = start[i][j] - lenth[i][j]

                # 2. 获取可选机器列表
                n_machine = Tmachine[i, lows:highs].tolist()
                n_time = Tmachinetime[i, lows:highs].tolist()

                # 3. 【改进策略】：随机选择机器（而不是只选最快的）
                # 这样可以避免所有工件都挤在“最快”的机器上，实现负载均衡
                if len(n_machine) > 0:
                    random_idx = random.randint(0, len(n_machine) - 1)
                    mac = n_machine[random_idx]
                    time = n_time[random_idx]

                    # 更新染色体
                    m[global_op_idx] = mac
                    t[global_op_idx] = time

            global_op_idx += 1

    return w, m, t


def perm(begin, end, A, nums):
    if begin == end:
        A.append(nums.copy())
    else:
        for i in range(begin, end + 1):
            nums[begin], nums[i] = nums[i], nums[begin]  # 交换对应位置
            perm(begin + 1, end, A, nums)
            nums[begin], nums[i] = nums[i], nums[begin]
    return A


def location(job_num, job):
    # r = np.random.randint(2, 6, 1)[0]  # 生成2到5个变异的工件
    # w = random.sample(range(job_num), r)  # 生成对应工件编号
    if job_num < 2:
        r = 1
    else:
        upper_bound = min(6, job_num + 1)
        r = np.random.randint(2, upper_bound, 1)[0]

    w = random.sample(range(job_num), r)  # 生成对应工件编号

    A = []
    for i in w:
        loc = job.index(i)  # 工件出现的第一个位置
        A.append(loc)
    index = []
    index = perm(0, r - 1, index, A)  # 领域寻找
    return index


def job_mul(w, m, t, parm_fj, parm_mk, batch_sizes):
    C_finish, _, _, _, _, _, _ = calculate(w, m, t, parm_fj, parm_mk, batch_sizes)
    t1 = C_finish  # 原编码的目标计算

    job_num = parm_fj[0]
    job = w.tolist()
    result = location(job_num, job)
    mul = np.array(result[0])
    for re in result[1:]:  # 位置索引
        w[mul] = w[re]  # 更新编码
        C_finish, _, _, _, _, _, _ = calculate(w, m, t, parm_fj, parm_mk, batch_sizes)
        # 新编码的目标计算
        if C_finish > t1:  # 如果新编码目标都劣于原目标，不更新编码
            w[re] = w[mul]
        else:  # 否则，更新编码，并更新目标
            t1 = C_finish
    return w, m, t


def calculate(job, machine, machine_time, parm_fj, parm_mk, batch_sizes):
    job_num, machine_num = parm_fj[0], parm_fj[1]
    machines = parm_mk[2]

    jobtime = np.zeros((1, job_num))
    tmm = np.zeros((1, machine_num))

    list_M, list_S, list_W = [], [], []
    count = np.zeros((1, job_num), dtype=int)

    # rest 用于记录每台机器上的空闲时间段 (Idle Time Windows)
    # 结构为: rest[sig] = [[start1, end1], [start2, end2], ...]
    rest = [[] for _ in range(machine_num)]

    # 记录每个工件前置工序总数，以便从一维 machine 数组中取对应索引
    rember = [sum(machines[:i]) for i in range(len(machines))]

    # 记录每个工件的最终完工时间
    job_completion_times = np.zeros(job_num)

    for i in range(job.shape[0]):
        svg = int(job[i])  # 当前调度的工件编号 (0-based)
        index = rember[svg] + count[0, svg]
        sig = int(machine[index]) - 1  # 机器编号 (0-based)

        batch_size = batch_sizes[svg]
        proc_time = machine_time[index] * batch_size  # 当前工序总加工时间

        job_ready_time = jobtime[0, svg]  # 当前工件允许的最早开工时间（若为首道工序则是0）

        signal = 0  # 是否成功插入空闲片段的标志
        startime = -1

        # 【修复1 & 修复2】：取消了首道工序不能插空的限制；改为正向遍历空闲片段
        if len(rest[sig]) > 0:
            for m in range(len(rest[sig])):
                gap_start = rest[sig][m][0]
                gap_end = rest[sig][m][1]

                # 尝试在这个空隙中排产，开工时间是【工件就绪时间】与【空隙开始时间】的较大值
                begin = max(job_ready_time, gap_start)
                finish_time = begin + proc_time

                # 验证这个空隙是否足够装下该工序
                if finish_time <= gap_end:
                    startime = begin
                    signal = 1

                    # 【修复3】：完美切割被占用的空闲时间段
                    # 删掉被占用的整段空隙，把剩下的头尾空隙重新放回列表中
                    del rest[sig][m]

                    # 注意 insert 顺序：先插入后半段，再插入前半段，保证列表的时序(升序)不被打乱
                    if finish_time < gap_end:
                        rest[sig].insert(m, [finish_time, gap_end])
                    if gap_start < begin:
                        rest[sig].insert(m, [gap_start, begin])

                    break  # 找到了【最早的】可用空隙，立刻跳出遍历！

        # 如果所有的空闲片段都装不下，只能接在机器当前的末尾
        if signal == 0:
            startime = max(job_ready_time, tmm[0, sig])

            # 如果实际开工时间大于机器当前的最后完工时间，说明中间产生了一段新的、未来可利用的空隙！
            if startime > tmm[0, sig]:
                rest[sig].append([tmm[0, sig], startime])

            # 更新该机器的最后完工时间水位线
            tmm[0, sig] = startime + proc_time

        # 刷新该工件最新完工状态
        jobtime[0, svg] = startime + proc_time

        # 记录给外部（画图、评估）使用的数据
        list_M.append(sig + 1)
        list_S.append(startime)
        list_W.append(proc_time)
        count[0, svg] += 1
        job_completion_times[svg] = jobtime[0, svg]

    M_last = np.argmax(tmm[0]) + 1  # 结束最晚的机器编号
    C_finish = max(tmm[0])  # 整个车间的 Makespan (最大完工时间)
    ranks_job_times = list_sort(job_completion_times)  # 依据完工先后产生的排名次序

    return C_finish, list_M, list_S, list_W, M_last, ranks_job_times, job_completion_times


def text_draw(job, machine, machine_time, parm_fj, parm_mk, batch_sizes, step, priority):
    C_finish, list_M, list_S, list_W, M_last, ranks_job_times, job_completion_times = calculate(job, machine,
                                                                                                machine_time, parm_fj,
                                                                                                parm_mk, batch_sizes)
    robot_index = list(set(list_M))  # 获得机器编号
    every_step = []
    for i in step:
        for j in range(1, i + 1):
            every_step.append(j)

    # 输出每个机器排了哪些工序
    k = 1
    for i in range(len(list_M)):
        if every_step[i] == 1 and i != 0:
            k = k + 1
        if i == 0:
            kk = -1  # 用于第一次给KK赋值
        if k != kk:
            flag = 0
            for j in range(len(job)):
                if job[j] + 1 == k:
                    kk = k
                    flag += 1
                    # print(f"编号为{list_M[j]}的机器加工了编号为{k}的订单（工件）的第{flag}步")
    max_day = 1  # 用于记录天数最大值
    for i in range(len(job_completion_times)):
        day = job_completion_times[i] // (3600 * 24) + 1
        # print(f"编号为{i+1}的订单（工件）的完工时间是{job_completion_times[i]},位于第{day}天")  # 输出每天加工的工件
        if day > max_day:
            max_day = day
    # 存储每一天对应的完工工件
    df = pd.DataFrame(columns=["第" + str(i) + "天" for i in range(1, int(max_day) + 1)])
    day_list = [0 for i in range(int(max_day))]
    priority_score = 0  # 计算优先级分数
    for i in range(len(job_completion_times)):
        day = int(job_completion_times[i] // (3600 * 24) + 1)
        day_list[day - 1] += 1
        priority_score += ranks_job_times[i] * priority[i]
        df.at[day_list[day - 1], "第" + str(day) + "天"] = f"编号为{i + 1}的订单（工件）"
    df.loc[1, 'priority_score'] = priority_score
    # df.to_excel(r".\日期安排\日期安排(优先级).xlsx", index=False)


def draw(job, machine, machine_time, parm_fj, parm_mk, batch_sizes, best_value):
    # 假设 calculate 函数返回完工时间以及相关数据
    C_finish, list_M, list_S, list_W, M_last, ranks_job_times, job_completion_times = calculate(job, machine,
                                                                                                machine_time, parm_fj,
                                                                                                parm_mk, batch_sizes)
    machine_num = parm_fj[1]

    # 获取工件的数量并为每个工件分配一个唯一的颜色
    unique_jobs = np.unique(job)  # 获取唯一的工件编号
    cmap = plt.get_cmap('tab20')  # 获取颜色映射
    color_map = {job_id: cmap(i % cmap.N) for i, job_id in enumerate(unique_jobs)}  # 为每个工件分配颜色

    figure, ax = plt.subplots(figsize=(15, 10))  # 创建画布

    # 绘制每个工件的条形图，并为每个条形图设置标签
    for i in range(len(job)):
        color = color_map[job[i]]  # 根据工件编号获取对应的颜色
        plt.barh(y=list_M[i], width=list_W[i], left=list_S[i], height=0.5, color=color, edgecolor='black')
        plt.text(list_S[i] + list_W[i] / 32, list_M[i], '%.0f' % (job[i] + 1), color='black', fontsize=10,
                 weight='bold')

    # 绘制完工时间的竖直线
    plt.axvline(x=C_finish, color='black', linestyle='-.')

    # 设置x轴标签和标题
    plt.xlabel("Processing time", fontsize=22)
    plt.title(f"Gantt\nCompletion time={C_finish:.1f}", fontsize=22)  # 使用 f-string 格式化
    plt.ylabel("Machine", fontsize=22)

    # 设置y轴刻度
    plt.yticks(range(1, machine_num + 1), ['M%.0f' % i for i in range(1, machine_num + 1)], fontsize=14)
    plt.xticks(fontsize=14)
    out_path = f'./images/gantt/gantt_{best_value}.png'
    savefig_no_overwrite(out_path)
    # 显示图例
    plt.show()


def draw_gantt_png_with_op_labels(job, machine, machine_time, parm_fj, parm_mk, batch_sizes, best_value):
    """
    【新增模块】绘制带 "工件-工序" (如 1-2) 标签的 PNG 甘特图。
    如果工序块太短会自动缩小字体，实在太短则不显示文字以防重叠。
    """
    # 重新计算一次，获取甘特图绘制所需的数据
    C_finish, list_M, list_S, list_W, M_last, _, _ = calculate(job, machine, machine_time, parm_fj, parm_mk,
                                                               batch_sizes)
    machine_num = parm_fj[1]

    # 获取唯一的工件编号并分配颜色
    unique_jobs = np.unique(job)
    cmap = plt.get_cmap('tab20')
    color_map = {job_id: cmap(int(job_id) % cmap.N) for job_id in unique_jobs}

    fig, ax = plt.subplots(figsize=(15, 10))

    # 用一个字典来记录每个工件当前进行到了第几道工序
    op_counters = {}

    for i in range(len(job)):
        job_idx = int(job[i])  # 工件ID (0-based)

        # 统计工序累加
        if job_idx not in op_counters:
            op_counters[job_idx] = 0
        op_counters[job_idx] += 1
        op_num = op_counters[job_idx]  # 当前是第几道工序

        color = color_map[job_idx]
        m_id = list_M[i]
        start = list_S[i]
        duration = list_W[i]

        # 绘制工序块
        ax.barh(y=m_id, width=duration, left=start, height=0.5, color=color, edgecolor='black')

        # === 动态调整字体大小逻辑 ===
        label_text = f"{job_idx + 1}-{op_num}"  # 转换为 1-based 显示，例如 1-2

        # 判断当前工序块的宽度占总完工时间 (C_finish) 的比例
        if duration > C_finish * 0.015:
            # 块足够长，正常显示粗体大字
            ax.text(start + duration / 2, m_id, label_text, ha='center', va='center', color='black', fontsize=10,
                    weight='bold')
        elif duration > C_finish * 0.008:
            # 块比较短，缩小字体显示
            ax.text(start + duration / 2, m_id, label_text, ha='center', va='center', color='black', fontsize=6,
                    weight='bold')
        # 如果 <= C_finish * 0.008，实在太短就不画了，保持图面整洁

    # 绘制最大完工时间虚线和坐标轴修饰
    ax.axvline(x=C_finish, color='black', linestyle='-.')
    ax.set_xlabel("Processing time", fontsize=22)
    ax.set_title(f"Gantt with Operations (Job-Op)\nCompletion time={C_finish:.1f}", fontsize=22)
    ax.set_ylabel("Machine", fontsize=22)
    ax.set_yticks(range(1, machine_num + 1))
    ax.set_yticklabels([f'M{i}' for i in range(1, machine_num + 1)], fontsize=14)
    ax.tick_params(axis='x', labelsize=14)

    # 自动防覆盖保存
    out_path = f'./images/gantt/gantt_op_labels_{best_value}.png'
    savefig_no_overwrite(out_path)
    plt.close(fig)
    print(f"带工序标签的PNG甘特图已保存为: {out_path}")

# ==========================================================
# 【新增】绘制 SVG 甘特图（Matplotlib 原生实现，标准版，无数字）
# ==========================================================
def draw_gantt_svg_matplotlib(operations, makespan, filename="gantt_chart.svg"):
    """
    使用 Matplotlib 绘制符合目标风格的 SVG 甘特图（不带数字标签）。
    """
    _draw_gantt_svg_base(operations, makespan, filename, with_labels=False)


# ==========================================================
# 【新增】绘制 SVG 甘特图（Matplotlib 原生实现，带数字版）
# ==========================================================
def draw_gantt_svg_with_labels(operations, makespan, filename="gantt_chart_labeled.svg"):
    """
    使用 Matplotlib 绘制符合目标风格的 SVG 甘特图（带工件数字标签）。
    """
    _draw_gantt_svg_base(operations, makespan, filename, with_labels=True)


def _draw_gantt_svg_base(operations, makespan, filename, with_labels=False):
    """
    内部绘图逻辑，支持选择是否绘制 Label。
    """
    if not operations:
        return

    # 1. 准备数据
    machine_ids = sorted(list(set(op['machine_id'] for op in operations)))
    job_ids = sorted(list(set(op['job_id'] for op in operations)))

    # 2. 定义目标配色 (Tableau 20 风格)
    cmap = plt.get_cmap('tab20')
    job_color_map = {jid: cmap((jid - 1) % 20) for jid in job_ids}

    # 3. 创建图形
    fig_height = max(6, len(machine_ids) * 0.8 + 2)
    fig, ax = plt.subplots(figsize=(16, fig_height))

    # 4. 绘制条形 (Gantt Bars)
    for op in operations:
        m = op['machine_id']
        start = op['start']
        duration = op['end'] - op['start']
        jid = op['job_id']

        # 绘制矩形条
        ax.barh(
            y=m,
            width=duration,
            left=start,
            height=0.6,
            color=job_color_map[jid],
            edgecolor='black',
            linewidth=0.8,
            align='center'
        )

        # === 新增逻辑：如果 with_labels 为 True，则绘制数字 ===
        if with_labels:
            # 仅当条形宽度足够时才绘制，避免拥挤 (阈值可调，这里设为总时长的 1.5%)
            if duration > makespan * 0.015:
                ax.text(
                    start + duration / 2,
                    m,
                    str(jid),
                    ha='center',
                    va='center',
                    color='white',  # 白色文字
                    fontweight='bold',  # 加粗
                    fontsize=9,
                    family='serif'  # 保持字体一致
                )

    # 5. 设置坐标轴格式
    ax.set_yticks(machine_ids)
    ax.set_yticklabels([f"Machine {i}" for i in machine_ids], fontsize=12)
    ax.set_xlabel("Time", fontsize=14)
    ax.set_title(f"Completion time = {makespan:.2f}", fontsize=16, weight='bold')

    # 6. 绘制最大完工时间虚线 & 调整刻度
    ax.axvline(x=makespan, color='black', linestyle='--', linewidth=1.0)

    # 获取并调整 X 轴刻度，确保最大值显示
    ax.set_xlim(0, makespan * 1.05)
    locator = ax.xaxis.get_major_locator()
    current_ticks = locator.tick_values(0, makespan * 1.05)

    # 过滤掉和 makespan 太近的刻度，防止重叠
    filtered_ticks = [
        t for t in current_ticks
        if abs(t - makespan) > makespan * 0.03 and 0 <= t <= makespan * 1.05
    ]
    filtered_ticks.append(makespan)
    filtered_ticks.sort()
    ax.set_xticks(filtered_ticks)

    # 网格线
    ax.grid(True, axis='x', linestyle='--', alpha=0.5, color='gray')
    ax.set_axisbelow(True)

    # 7. 设置图例
    legend_patches = []
    for jid in job_ids:
        patch = mpatches.Patch(facecolor=job_color_map[jid], edgecolor='black', label=f'Job {jid}')
        legend_patches.append(patch)

    ax.legend(
        handles=legend_patches,
        loc='upper center',
        bbox_to_anchor=(0.5, -0.08),
        ncol=min(10, len(job_ids)),
        frameon=False,
        fontsize=10
    )

    # 8. 调整范围
    ax.set_ylim(min(machine_ids) - 1, max(machine_ids) + 1)

    # 9. 保存为 SVG
    dir_name = os.path.dirname(filename)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)

    final_path = filename
    if os.path.exists(final_path):
        base, ext = os.path.splitext(filename)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_path = f"{base}_{ts}{ext}"

    plt.savefig(final_path, format='svg', bbox_inches='tight')
    plt.close(fig)
    print(f"甘特图(SVG)已成功保存为: {final_path} (Matplotlib Style, Labels={with_labels})")


def perform_exchange(current_population, popsize, exchange_ratio):
    num_subpopulations = len(current_population)
    # new_population = [[] for _ in range(num_subpopulations)]

    for i in range(num_subpopulations):
        for j in range(popsize // math.ceil((1 / exchange_ratio))):  # 交换20%的个体
            worst_individual_index = max(range(len(current_population[i])), key=lambda x: current_population[i][x][3])
            del current_population[i][worst_individual_index]

            next_subpopulation_index = (i + 1) % num_subpopulations

            best_individual_index = min(range(len(current_population[i])), key=lambda x: current_population[i][x][3])
            best_individual = current_population[i][best_individual_index]
            current_population[next_subpopulation_index].append(best_individual)

        print(f"子群{i + 1}的最差个体已删除，最优个体复制到子群{next_subpopulation_index + 1}")

    print("完成一轮交换")
    return current_population


def ne_igs_local_search(job, machine, machine_time, calculate, parm_fj, parm_mk, batch_sizes, num_removed_jobs=None):
    if num_removed_jobs is None:
        num_removed_jobs = max(1, len(job) // 4)  # 设置默认值

    best_job_order = job.tolist()
    best_machine_order = machine.tolist()
    best_machine_time = machine_time.tolist()
    best_completion_time, _, _, _, _, _, _ = calculate(job, machine, machine_time, parm_fj, parm_mk, batch_sizes)

    n = len(best_job_order)
    improved = True
    while improved:
        improved = False

        # 随机移除作业
        removed_jobs_indices = random.sample(range(n), num_removed_jobs)
        removed_jobs = [best_job_order[i] for i in removed_jobs_indices]  # 提取被移除的作业
        remaining_jobs = [job for i, job in enumerate(best_job_order) if i not in removed_jobs_indices]

        for job_to_insert in removed_jobs:
            best_insertion_index = -1
            best_insertion_completion_time = float('inf')

            # 尝试在剩余作业中找到最佳插入位置
            for i in range(len(remaining_jobs) + 1):
                new_job_order = remaining_jobs[:i] + [job_to_insert] + remaining_jobs[i:]
                completion_time, _, _, _, _, _, _ = calculate(np.array(new_job_order), np.array(best_machine_order),
                                                              np.array(best_machine_time), parm_fj, parm_mk,
                                                              batch_sizes)

                if completion_time < best_insertion_completion_time:
                    best_insertion_completion_time = completion_time
                    best_insertion_index = i

            remaining_jobs.insert(best_insertion_index, job_to_insert)

        new_completion_time, _, _, _, _, _, _ = calculate(np.array(remaining_jobs), np.array(best_machine_order),
                                                          np.array(best_machine_time), parm_fj, parm_mk, batch_sizes)

        # 如果新方案的完工时间更好，则更新最佳方案
        if new_completion_time < best_completion_time:
            best_completion_time = new_completion_time
            best_job_order = remaining_jobs[:]
            improved = True

    return np.array(best_job_order), np.array(best_machine_order), np.array(best_machine_time), best_completion_time


def adaptive_crossover_mutation_rates(epcho, sum_epcho, parm_ga, a=0.1, b=0.1):
    Pc_base = parm_ga[2]
    Pm_base = parm_ga[3]
    Pc = Pc_base * (1 - epcho / sum_epcho) ** a
    Pm = Pm_base * (1 - epcho / sum_epcho) ** b

    return Pc, Pm


def ga_multiprocess(parm_ga, parm_mk, parm_fj, batch_sizes, priority, weight, queue, subpopulation_index,
                    current_population, lock):
    # start_time = tm.time()
    generation, popsize = parm_ga[0], parm_ga[1]
    work = parm_mk[3]
    all_subpopulations_completion_time = []
    if current_population is None:
        current_population = []
        flag = 1
    else:
        flag = 0

    answer = []
    score_list1 = []  # 存储优先级与完工时间相乘的分数
    work_job1, work_job = np.zeros((popsize, len(work))), np.zeros((popsize, len(work)))
    work_M1, work_M = np.zeros((popsize, len(work))), np.zeros((popsize, len(work)))
    work_T1, work_T = np.zeros((popsize, len(work))), np.zeros((popsize, len(work)))

    completion_times = []
    for gen in range(generation):
        if gen == 0 and flag == 1:
            for i in range(popsize):
                job, machine, machine_time = create_job(parm_fj, parm_mk)
                C_finish, _, _, _, _, ranks1, _ = calculate(job, machine, machine_time, parm_fj, parm_mk, batch_sizes)
                priority_ranks_score = priority_ranks(priority, ranks1)
                score_list1.append(priority_ranks_score)  # 注意完工时间
                answer.append(C_finish)
                work_job[i] = job
                work_M[i] = machine
                work_T[i] = machine_time

            next_index = select(popsize, popsize, answer)
            work_job, work_M, work_T = work_job[next_index], work_M[next_index], work_T[next_index]
            answer = np.array(answer)[next_index].tolist()

        if flag == 0:
            work_job, work_M, work_T, answer, score_list1 = zip(*current_population)
            work_job = np.array(work_job)
            work_M = np.array(work_M)
            work_T = np.array(work_T)
            answer = list(answer)
            score_list1 = list(score_list1)
            flag = 1

        answer1 = []  # 子代完工时间
        score_list2 = []
        for i in range(0, popsize, 2):  # 恢复原代码
            # 确保不越界
            if i + 1 >= popsize:
                # 如果popsize是奇数，最后一个个体直接复制
                W1, M1, T1 = work_job[i], work_M[i], work_T[i]
                C_finish, _, _, _, _, ranks1, _ = calculate(W1, M1, T1, parm_fj, parm_mk, batch_sizes)
                priority_ranks_score = priority_ranks(priority, ranks1)
                score_list2.append(priority_ranks_score)
                answer1.append(C_finish)
                work_job1[i] = W1
                work_M1[i] = M1
                work_T1[i] = T1
                break
            
            W1, M1, T1 = work_job[i], work_M[i], work_T[i]
            W2, M2, T2 = work_job[i + 1], work_M[i + 1], work_T[i + 1]

            # 自适应交叉率和变异率
            Pc1, Pm1 = adaptive_crossover_mutation_rates(gen, generation, parm_ga)
            Pc2, Pm2 = adaptive_crossover_mutation_rates(gen, generation, parm_ga)

            if np.random.rand() < Pc1:
                M1, T1, M2, T2 = ma_cross(M1, T1, M2, T2)
                W1, W2 = job_cross(W1, W2)

            if np.random.rand() < Pm1:
                W1, M1, T1 = ma_mul(W1, M1, T1, parm_fj, parm_mk)
                W1, M1, T1 = job_mul(W1, M1, T1, parm_fj, parm_mk, batch_sizes)

            if np.random.rand() < Pc2:
                M1, T1, M2, T2 = ma_cross(M1, T1, M2, T2)
                W1, W2 = job_cross(W1, W2)

            if np.random.rand() < Pm2:
                W2, M2, T2 = ma_mul(W2, M2, T2, parm_fj, parm_mk)
                W2, M2, T2 = job_mul(W2, M2, T2, parm_fj, parm_mk, batch_sizes)

            C_finish, _, _, _, _, ranks2, _ = calculate(W1, M1, T1, parm_fj, parm_mk, batch_sizes)
            priority_ranks_score = priority_ranks(priority, ranks2)
            score_list2.append(priority_ranks_score)
            answer1.append(C_finish)
            C_finish, _, _, _, _, ranks2, _ = calculate(W2, M2, T2, parm_fj, parm_mk, batch_sizes)
            priority_ranks_score = priority_ranks(priority, ranks2)
            score_list2.append(priority_ranks_score)
            answer1.append(C_finish)

            work_job1[i] = W1
            work_job1[i + 1] = W2
            work_M1[i] = M1
            work_M1[i + 1] = M2
            work_T1[i] = T1
            work_T1[i + 1] = T2

        W, M, T = np.vstack((work_job, work_job1)), np.vstack((work_M, work_M1)), np.vstack((work_T, work_T1))
        A = answer + answer1
        B = score_list1 + score_list2
        Z_min = A.index(min(A))

        next_index = select(popsize, 2 * popsize, calculate_fitness(A, B, weight))
        work_job, work_M, work_T = W[next_index], M[next_index], T[next_index]
        answer = np.array(A)[next_index].tolist()
        score_list1 = np.array(B)[next_index].tolist()
        best_index = answer.index(min(answer))
        if min(answer) > min(A):
            work_job[best_index], work_M[best_index], work_T[best_index] = W[Z_min], M[Z_min], T[Z_min]
            answer[best_index] = min(A)
            score_list1[best_index] = min(B)

        # 输出当前子群的进度和完工时间
        print(f'子群{subpopulation_index + 1}进度：{gen + 1}/{generation}')
        print(f'子群{subpopulation_index + 1}完工时间：{min(answer)}')
        print(f"子群{subpopulation_index + 1}优先度平均分数为：{sum(B) / len(B)}\n")

        completion_times.append(min(answer))
        all_subpopulations_completion_time.append(min(answer))

    # 局部搜索
    best_local_job, best_local_machine, best_local_machine_time, best_local_completion_time = ne_igs_local_search(
        work_job[best_index], work_M[best_index], work_T[best_index], calculate, parm_fj, parm_mk, batch_sizes)

    current_population = [(work_job[i], work_M[i], work_T[i], answer[i], score_list1[i]) for i in range(popsize)]

    # 修改此处，加入 subpopulation_index 以便主进程对应
    result = [subpopulation_index, current_population, all_subpopulations_completion_time, best_local_job, best_local_machine,
              best_local_machine_time, best_local_completion_time]

    with lock:
        queue.put_nowait(result)


def save_ga_gantt_info_pkl(
        path: str,
        best_job,
        best_machine,
        best_machine_time,
        parm_fj,
        parm_mk,
        batch_sizes,
        best_completion_time,
):
    """
    将 GA 得到的画甘特图所需关键信息保存为一个 pkl 文件。
    """
    dir_name = os.path.dirname(path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)

    payload = {
        "job": np.array(best_job),
        "machine": np.array(best_machine),
        "machine_time": np.array(best_machine_time),
        "parm_fj": parm_fj,
        "parm_mk": parm_mk,
        "batch_sizes": batch_sizes,
        "best_completion_time": float(best_completion_time),
    }

    with open(path, "wb") as f:
        pickle.dump(payload, f)

    print(f"[GA] 甘特图关键信息已保存为 pkl: {path}")


def ga(
        parm_ga,
        parm_mk,
        parm_fj,
        batch_sizes,
        priority,
        weight,
        step,
        exchange_ratio,
        schedule_pkl_path: Optional[str] = "result/pkl/ga_schedule_info.pkl",
        save_viz: bool = True,
):
    exchange_iterations = parm_ga[5]
    num_subpopulations = parm_ga[4]
    popsize = parm_ga[1]

    all_subpopulations_completion_times = [[] for _ in range(num_subpopulations)]
    best_global_individual = None
    best_global_completion_time = float('inf')
    all_best_individuals = []
    current_population = [None] * num_subpopulations

    # 获取逻辑核心数
    num_cores = psutil.cpu_count(logical=True)

    for exchange_iter in range(exchange_iterations + 1):
        best_individuals = []
        num_tasks = num_subpopulations
        processes = []
        queue = Manager().Queue()
        lock = Lock()

        # ==========================================
        # 【新增 & 修复 1】计算 CPU 核心空闲率并动态分配
        # ==========================================
        print("\n" + "="*40)
        print(f"正在检测 {num_cores} 个 CPU 核心的空闲状态 (0.5s)...")
        cpu_usages = psutil.cpu_percent(interval=0.5, percpu=True)
        idle_rates = []

        for core_id, usage in enumerate(cpu_usages):
            idle_rate = 100.0 - usage
            idle_rates.append((core_id, idle_rate))
            print(f"  -> CPU 核心 {core_id:>2}: 空闲率 {idle_rate:>5.1f}%")

        # 按空闲率从高到低排序
        sorted_cores = sorted(idle_rates, key=lambda x: x[1], reverse=True)
        # 挑选最空闲的核心，若子群数(num_tasks)大于核心数，则取模循环利用
        assigned_cores = [sorted_cores[i % num_cores][0] for i in range(num_tasks)]
        print(f"本次分配的 CPU 核心列表: {assigned_cores}")
        print("="*40 + "\n")

        for i in range(num_tasks):
            p = Process(target=ga_multiprocess,
                        args=(parm_ga, parm_mk, parm_fj, batch_sizes, priority, weight, queue, i, current_population[i],
                              lock))
            p.start()
            psutil.Process(p.pid).cpu_affinity([assigned_cores[i]])  # 指定进程运行在最空闲的CPU上
            tm.sleep(0.5)
            processes.append(p)

        # ==========================================
        # 【修复 5 & 修复 2】必须先清空 Queue，再 Join 进程
        # ==========================================
        completed_tasks = 0
        while completed_tasks < num_tasks:
            # get() 会阻塞等待直到有进程 put 数据
            res = queue.get()

            # 精准对号入座，拒绝串线
            sub_idx = res[0]
            current_population[sub_idx] = res[1]
            all_subpopulations_completion_times[sub_idx] = all_subpopulations_completion_times[sub_idx] + res[2]

            # 将该子群的局部最优解加入备选池
            best_local_job, best_local_machine, best_local_machine_time, best_local_completion_time = res[3], res[4], res[5], res[6]
            best_individuals.append((best_local_job, best_local_machine, best_local_machine_time, best_local_completion_time))

            completed_tasks += 1

        # 此时队列已经抽空，子进程不会再因为管道写满而被反向死锁阻塞，可以安全销毁
        for p_index, p in enumerate(processes):
            print(f"准备销毁进程 {p_index + 1}")
            p.join()
            print(f"销毁进程成功 {p_index + 1}")

        for individual in best_individuals:
            if individual[3] < best_global_completion_time:
                best_global_individual = individual
                best_global_completion_time = individual[3]

        all_best_individuals.append(best_individuals)
        if exchange_iter < exchange_iterations:
            print(f"开始第 {exchange_iter + 1} 次交换")
            new_population = perform_exchange(current_population, popsize, exchange_ratio)
            current_population = new_population
            print(f"第 {exchange_iter + 1} 次交换完成")

    if best_global_individual:
        print(f"全局最优个体的完工时间：{best_global_completion_time}")
        
        if save_viz:
            text_draw(best_global_individual[0], best_global_individual[1], best_global_individual[2], parm_fj, parm_mk,
                      batch_sizes, step, priority)
            draw(best_global_individual[0], best_global_individual[1], best_global_individual[2], parm_fj, parm_mk,
                 batch_sizes, best_global_completion_time)

            plt.figure(figsize=(30, 10))
            for i, completion_times in enumerate(all_subpopulations_completion_times):
                plt.plot(range(1, len(completion_times) + 1), completion_times, label=f"subgroup {i + 1}")
            plt.xlabel("Number of iterations")
            plt.ylabel("Completion time")
            plt.title("An iterative graph of changes for each subgroup")
            plt.legend()
            plt.grid(True)
            curve_path = f'./images/curve/iter_image_{best_global_completion_time}.png'
            savefig_no_overwrite(curve_path)
            plt.show()

    if best_global_individual:
        print("最优个体的完工时间：")
        best_job_completion_times = \
            calculate(best_global_individual[0], best_global_individual[1], best_global_individual[2], parm_fj, parm_mk,
                      batch_sizes)[6]
        for i, time in enumerate(best_job_completion_times):
            print(f"工件 {i + 1} 的完工时间: {time}")

        if save_viz:
            # ======= 【修改】连续生成两张 SVG 甘特图并保存 =======
            print("\n正在生成目标风格 SVG 甘特图...")

            # 1. 重算一遍获取详细调度数据
            C_finish_svg, list_M_svg, list_S_svg, list_W_svg, _, _, _ = calculate(
                best_global_individual[0],
                best_global_individual[1],
                best_global_individual[2],
                parm_fj, parm_mk, batch_sizes
            )

            # 2. 构造 SVG 绘图所需数据结构
            svg_ops = []
            job_seq = best_global_individual[0]

            for i in range(len(job_seq)):
                job_idx = int(job_seq[i])  # 0-based job index
                job_id_real = job_idx + 1  # 1-based job id for display

                machine_id = list_M_svg[i]  # calculate 返回的已经是 1-based
                start_time = list_S_svg[i]
                duration = list_W_svg[i]
                end_time = start_time + duration

                svg_ops.append({
                    'job_id': job_id_real,
                    'machine_id': machine_id,
                    'start': start_time,
                    'end': end_time
                })

            # 3. 调用绘图函数（保存原版）
            svg_path_normal = f'./images/gantt/gantt_svg_{best_global_completion_time}.svg'
            draw_gantt_svg_matplotlib(svg_ops, best_global_completion_time, svg_path_normal)

            # 4. 调用绘图函数（保存带Label版）
            svg_path_labeled = f'./images/gantt/gantt_svg_{best_global_completion_time}_labeled.svg'
            draw_gantt_svg_with_labels(svg_ops, best_global_completion_time, svg_path_labeled)
            # ===============================================
            # 5. 保存带工序标签的png图
            print("\n正在生成带 工件-工序 标签的 PNG 甘特图...")
            draw_gantt_png_with_op_labels(
                best_global_individual[0],
                best_global_individual[1],
                best_global_individual[2],
                parm_fj,
                parm_mk,
                batch_sizes,
                best_global_completion_time
            )

        # ======= 新增：保存甘特图关键信息到 pkl =======
        best_job, best_machine, best_machine_time, best_ct = best_global_individual
        if schedule_pkl_path:
            save_ga_gantt_info_pkl(
                path=schedule_pkl_path,
                best_job=best_job,
                best_machine=best_machine,
                best_machine_time=best_machine_time,
                parm_fj=parm_fj,
                parm_mk=parm_mk,
                batch_sizes=batch_sizes,
                best_completion_time=best_ct,
            )
        # ==========================================

    return (
        best_global_individual[0],  # job
        best_global_individual[1],  # machine
        best_global_individual[2],  # machine_time
        all_best_individuals,
        best_global_completion_time
    )
