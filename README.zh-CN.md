# Trade-off Q 如何为无人机集群选择轮换频率

## 论文与引用

**[Energy Efficient Scheduling for Position Reconfiguration of Swarm Drones](https://ieeexplore.ieee.org/document/10738474/)**<br>
Han Liu, Mingxin Wei, Shuai Zhao, Hui Cheng, and Kai Huang<br>
*IEEE Transactions on Automation Science and Engineering (T-ASE)* · Vol. 22 · pp. 8400–8414 · 2025

[IEEE Xplore](https://ieeexplore.ieee.org/document/10738474/) · [DOI](https://doi.org/10.1109/TASE.2024.3485681) · [BibTeX](citation.bib) · [论文评述](docs/paper-review.md#zh) · **[English](README.md)**

![三机仿真中，A、B、C 依次值守 420 W 的 P1，其余两个位置各消耗 380 W。](results/handoffs.gif)

*三机轮换示意。时间标记表示每段悬停的开始时刻，动画只演示岗位交接。* [运行示例 ↓](#先看一个三机任务)

## Trade-off Q 为什么有效？

**无人机多久换一次位置，才能飞得更久？** 一直留在原位，第一架飞机耗尽电量时，其他飞机可能还有不少电。换得太勤，又会把省下的电花在移动上。

Trade-off Q 根据电池能量、位置功率和换位成本，直接算出**任务适合分几段**。无需整数规划求解器，每个场景只生成一份 HMK-HMA 排程。在 **960 个仿真场景**中，所选排程的续航平均达到各自搜索最佳续航的 **99.10%**。

[阅读完整推导与四机算例 →](docs/trade-off-q.zh-CN.md) · [选 Q 的代码](heuristic.py) · [仿真数据](results/) · [复现实验](#运行和复核)

### 按公式选 Q，续航离搜索最佳值有多近？

对每个场景，固定分组和调度规则，依次尝试 Q = 1 至 50。下图每个点代表一个场景，颜色表示公式选出的排程能达到该场景最佳可行排程续航的百分之多少。

![960 个场景中，688 个续航比至少为 99%，156 个在 98% 至 99% 之间，101 个在 95% 至 98% 之间，15 个低于 95%。](results/retention.zh-CN.png)

其中 **688 个场景**的续航比达到或超过 **99%**，全部场景的续航比中位数为 **99.48%**。这里的搜索范围限定在相同规则生成的候选排程内，无法据此保证全局最优。

### 什么时候多换一次位置反而少飞？

![单段、Trade-off Q 和两倍 Q 的平均续航分别达到各场景搜索最佳续航的 85.73%、99.10% 和 98.03%。](results/tradeoff_q.png)

把选出的 Q 翻倍，未用电量占初始总电量的比例平均只下降 **0.70 个百分点**，额外换位能耗占比却上升了 **1.72 个百分点**。多换位花掉的电，已经超过了轮换省下的电。

![换位能耗、换位时间对选 Q 的影响、接近最佳续航的 Q 的数量，以及不同初始电量下的续航波动。](results/why_q.zh-CN.png)

- **换位越慢，越倾向于少分几段。** 图 B 中，随着换位时间增加，公式和搜索选出的平均分段数都在下降。
- **同一场景可以有多个好选择。** 图 C 中，**960 个场景里有 858 个**存在至少两个不同的 Q，都能达到各自搜索最佳续航的 99% 以上。

[能量分解数据](results/tradeoff_q.csv) · [逐例枚举数据](results/q_sweep.csv) · [复现四联图](why_q.py) · [图表计算方法](docs/experiments.md#trade-off-q-in-the-figure)

## 先看一个三机任务

开头动图里，最上方的 P1 消耗 **420 W**，其余两个位置各消耗 **380 W**。每架无人机起飞时都有 **80 kJ** 电量。沿下图第一行看，就能读出 A、B、C 分别在什么时候接手 P1。

![A、B、C 各值守 P1 一段，两次换位各用时 10 秒。](results/rotation.png)

三段悬停合计 **181.02 秒**，两次换位合计 **20 秒**，这次仿真任务共持续 **201.02 秒**。

建议使用 Python 3.12。在仓库根目录运行以下命令，三机示例只需要 NumPy。

~~~bash
python -m pip install numpy
python demo.py
~~~

<details>
<summary>创建虚拟环境，或换成自己的参数</summary>

运行 `python -m venv .venv` 创建环境。Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1` 激活，macOS 和 Linux 用 `source .venv/bin/activate` 激活，然后在环境里安装 NumPy。

可以把 [experiment()](demo.py) 中的换位时间从 10 秒改成 5 秒或 20 秒，再次运行示例。也可以直接调用调度函数。

~~~python
from demo import experiment
from heuristic import schedule

scenario = experiment()
group, positions, hover, result = schedule(scenario)
print(group.q, result.moves)  # 3 段，2 次换位
print(positions[0].tolist())  # [0, 1, 2]，首段各机的位置编号从 0 开始
print(round(result.lifetime, 2))  # 201.02 秒
~~~

</details>

### 三步读懂算法

| 步骤 | 解决的问题 | 三机示例 |
|---|---|---|
| **Trade-off Q** | 分成多少段？相邻两段可以保持原位。 | 3 段 |
| **HMK** | 谁去哪个位置？按初始电量分配负载预算，剩余预算多的飞机优先承担高功率位置。 | A → B → C 依次值守 P1 |
| **HMA** | 每段停留多久？扣除移动和等待能耗，再算出全队都能承担的最长等时悬停段。 | 每段 60.34 秒 |

仓库还提供 [MIQP-LP](optimize.py)。它先优化各机访问各位置的次数，再把次数分解为逐段排列，最后用线性规划分配悬停时长。在 960 个仿真场景中，SCIP 有 880 次在位置求解阶段达到时限。[模型与假设](docs/experiments.md)

## 960 个仿真场景

机群规模覆盖 3 至 100 架，标称电池时长覆盖 10 至 120 分钟。每个场景的六种策略使用完全相同的仿真输入。

### 在一张 100 m × 100 m 的地图上选 Q

![20 机不同初始电量的第一组试验。绿色点表示普通岗位，橙色点标出最高功率岗位。公式选出 5 段，枚举最佳为 9 段。](results/scenario.zh-CN.png)

左图的橙色岗位功率最高，达到 **798 W**。灰色区域是需要绕行的障碍物。右图中，公式选出 **Q = 5**，续航达到搜索最佳方案 **Q = 9** 的 **97.17%**。这个场景里，49 段和 50 段都不可行。

[逐例数据](results/bench.csv) · [位置和时长](results/schedules.jsonl) · [核验记录](results/validation.json) · [实验说明](docs/experiments.md)

## 运行和复核

安装完整依赖，运行单元测试，重放已保存的排程并重新生成图表。

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover
python validate_results.py
python figures.py
~~~

核验程序也会重新计算 Q 枚举结果。重新仿真时建议先运行 14 个小样本，再跑完整的 960 个场景。新结果写入 `runs/`。

~~~bash
python benchmark.py --tiny --jobs 2 --limit 0.2
python benchmark.py --jobs 4 --limit 1.5
python validate_results.py runs/full
python figures.py runs/full
~~~

[场景生成](scenarios.py) · [能耗模型](model.py) · [HMK-HMA](heuristic.py) · [MIQP-LP](optimize.py) · [其他策略](baselines.py)

本项目用于调度仿真。模型计入绕行障碍的时间，未模拟机群内部的避碰，也不发出飞控指令。

[MIT 许可证](LICENSE) · 版权所有 © 2026 Han Liu

感谢Codex 和 GPT-6.3帮助我整理好几年之前写的古法编程的代码。
