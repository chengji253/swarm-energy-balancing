# Trade-off Q for swarm energy balancing

## Paper

**[Energy Efficient Scheduling for Position Reconfiguration of Swarm Drones](https://ieeexplore.ieee.org/document/10738474/)**<br>
Han Liu, Mingxin Wei, Shuai Zhao, Hui Cheng, and Kai Huang<br>
*IEEE Transactions on Automation Science and Engineering (T-ASE)* · Vol. 22 · pp. 8400–8414 · 2025

[IEEE Xplore](https://ieeexplore.ieee.org/document/10738474/) · [DOI](https://doi.org/10.1109/TASE.2024.3485681) · [BibTeX](citation.bib) · [Paper review](docs/paper-review.md) · **[中文说明](README.zh-CN.md)**

![Three-drone simulation. A, B and C take turns at the 420 W position while the other two hold 380 W positions.](results/handoffs.gif)

*Three-drone demo. The timestamps mark the start of each hover segment. Motion is schematic.* [Run it ↓](#try-a-three-drone-mission)

## Why Trade-off Q works

**How often should the swarm change positions?** If the drones stay put, one battery can run out while the others still have charge. Rotate too often and the extra travel eats up the savings.

Trade-off Q uses battery energy, position power and transfer cost to choose **how many segments to schedule**. It builds one HMK-HMA schedule without an integer solver. Across **960 simulated missions**, the selected schedule delivered **99.10% of the best scanned lifetime on average**.

[Read the derivation and four-drone example →](docs/trade-off-q.md) · [Selection code](heuristic.py) · [Simulation data](results/) · [Reproduce the results](#run-the-experiments)

### How much does the choice of Q matter?

For each mission, we held grouping and scheduling rules fixed and tried Q = 1–50. Each dot compares the formula’s schedule with the longest feasible schedule in that case’s scan.

![Of 960 missions, 688 reached at least 99% of their scan best, 156 reached 98 to under 99%, 101 reached 95 to under 98% and 15 fell below 95%.](results/retention.png)

**688 missions reached at least 99%** of their own scan best. The median lifetime ratio was **99.48%**. The scan is a benchmark for these scheduling rules, with no claim of global optimality.

### When does another rotation pay off?

![One segment, Trade-off Q and double the selected count retain 85.73%, 99.10% and 98.03% of the best scanned lifetime on average.](results/tradeoff_q.png)

Doubling the selected count reduced unused charge by **0.70 percentage points** of initial energy. Extra travel consumed **1.72 points** more. The additional moves cost more energy than they freed up.

![Energy use, travel time sensitivity, counts of near-best Q values and lifetime by initial battery distribution.](results/why_q.png)

- **Longer transfers favor fewer segments.** In panel B, the formula and the scan follow the same trend as transfer time increases.
- **Several counts can work well.** In panel C, **858 of 960 scenarios** have at least two different Q values that each deliver 99% or more of the best scanned lifetime.

[Energy breakdown](results/tradeoff_q.csv) · [All Q scans](results/q_sweep.csv) · [Four-panel figure code](why_q.py) · [How to read the charts](docs/experiments.md#trade-off-q-in-the-figure)

## Try a three-drone mission

In the animation, the top position draws **420 W** and the other two draw **380 W** each. Every drone starts with **80 kJ**. Follow the top row below to see when A hands off to B, then B to C.

![A, B and C each cover P1 for one hover segment, with two ten-second handoffs.](results/rotation.png)

The three hover segments last **181.02 seconds** in total. The two handoffs take another **20 seconds**, bringing the simulated mission time to **201.02 seconds**.

Run the demo from the repository root with Python 3.12 and NumPy.

~~~bash
python -m pip install numpy
python demo.py
~~~

<details>
<summary>Set up a virtual environment or try your own inputs</summary>

Create an environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux. Install NumPy inside it.

Change the transfer time in [experiment()](demo.py) from 10 seconds to 5 or 20, then rerun the demo. You can also call the scheduler directly.

~~~python
from demo import experiment
from heuristic import schedule

scenario = experiment()
group, positions, hover, result = schedule(scenario)
print(group.q, result.moves)  # 3 segments, 2 moves
print(positions[0].tolist())  # [0, 1, 2] in the first segment
print(round(result.lifetime, 2))  # 201.02 seconds
~~~

</details>

### How the scheduler works

| Step | Decision | In the demo |
|---|---|---|
| **Trade-off Q** | Choose the number of hover segments. Consecutive segments can keep the same positions. | 3 segments |
| **HMK** | Give each drone a workload budget proportional to its starting energy. Assign high-power positions to those with the most budget left. | A → B → C at P1 |
| **HMA** | Deduct travel and waiting energy, then find the longest equal hover duration all drones can afford. | 60.34 s per segment |

The [MIQP-LP alternative](optimize.py) optimizes visit counts, converts them into assignments and uses a linear program to choose hover durations. In the stored run, SCIP reached its position-stage time limit in 880 of 960 cases. [Model and assumptions](docs/experiments.md)

## What the simulations show

The 960 synthetic scenarios cover 3–100 drones and nominal battery durations of 10–120 minutes. Each of the six policies receives the same inputs per scenario.

### One mission on a 100 m × 100 m map

![Positions and obstacles for the first 20-drone trial with unequal batteries. Trade-off Q selects 5 segments and the best scanned count is 9.](results/scenario.png)

The orange position on the left draws **798 W**. The gray blocks force detours. On the right, the formula chooses **Q = 5** and delivers **97.17%** of the lifetime at the scan’s best count, **Q = 9**. Counts 49 and 50 are infeasible in this trial.

[Per-run results](results/bench.csv) · [Schedules](results/schedules.jsonl) · [Validation](results/validation.json) · [Experiment guide](docs/experiments.md)

## Run the experiments

Install the full dependencies, run the tests, replay the stored schedules and regenerate the figures.

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover
python validate_results.py
python figures.py
~~~

The validator also recomputes the Q scan. For new simulations, start with 14 cases before running the full benchmark. Outputs go to `runs/`.

~~~bash
python benchmark.py --tiny --jobs 2 --limit 0.2
python benchmark.py --jobs 4 --limit 1.5
python validate_results.py runs/full
python figures.py runs/full
~~~

[Scenario generation](scenarios.py) · [Energy model](model.py) · [HMK-HMA](heuristic.py) · [MIQP-LP](optimize.py) · [Other policies](baselines.py)

This is a scheduling simulator. Travel times include obstacle detours. The model does not plan collision-free trajectories between drones or issue flight commands.

[MIT License](LICENSE) · Copyright © 2026 Han Liu

Thanks to Codex and GPT-6.3 for helping me clean up the code I wrote the old-fashioned way several years ago.
