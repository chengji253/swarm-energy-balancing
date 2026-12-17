# Experiment guide

[Project home](../README.md) · [Paper review](paper-review.md)

## Rebuild the README visuals

Run `python figures.py` to recreate all the visuals. The following two scripts also work independently after installing the full dependencies.

- [handoffs.py](../handoffs.py) uses the positions and hover start times from [demo.py](../demo.py) to animate [the two handoffs](../results/handoffs.gif). The symbols move along illustrative arcs. The loop restarts after the third segment. Only the printed timestamps follow the simulation clock.
- [case_figures.py](../case_figures.py) reads [the Q scans](../results/q_sweep.csv) and [the synthetic map](../data/simulation.npz). In the [dot plot](../results/retention.png), each case contributes one ratio, `chosen_t / best_t`. The [map and lifetime curve](../results/scenario.png) use the first trial at 20 drones on the swarm-size axis with unequal batteries. Gaps in the scan denote infeasible counts. The Chinese plots use the same font options as the four-panel figure below.

## Trade-off Q in the figure

Run `python tradeoff.py` to regenerate the [energy comparison](../results/tradeoff_q.png) and its [three-row table](../results/tradeoff_q.csv). The script rebuilds three schedules per case and checks each against the stored scan. The one-segment schedule allows initial repositioning. It can therefore differ from the Fixed policy. The last row doubles each case's selected integer count.

**Energy bars.** Let $E$ be the total starting energy, $C$ the total hover power across positions, $D$ the time spent in transitions, $M$ the energy spent moving and waiting, and $L$ the charge left at first depletion. Hovering for the same duration would cost $CD$, so the extra energy spent on travel is $M-CD$. The two bar components are $L/E$ and $(M-CD)/E$. Their sum is $1-CT/E$ by energy conservation, where $T$ is mission lifetime.

**Lifetime column.** For each scenario, divide the schedule's lifetime by the largest feasible lifetime in its own HMK-HMA scan over Q = 1 through 50. Average those ratios across 960 cases. This column uses a different denominator from the energy bars. The one-versus-50 comparison counts scheduling candidates. It makes no claim about wall-clock speedup.

### Four-panel figure

Run `python why_q.py` to rebuild the [four-panel figure](../results/why_q.png) on its own. The full `python figures.py` command also runs this step. The [Chinese version](../results/why_q.zh-CN.png) requires Microsoft YaHei, Noto Sans CJK SC, PingFang SC or SimHei. The script skips that version when none is installed.

- **A** adds a fixed Q of 4 and the best feasible Q from each scan to the energy comparison above.
- **B** multiplies all travel times by 0.25, 0.5, 1, 2 and 4. For each scale, the script recalculates Trade-off Q and compares its mean with the mean best Q from a fresh scan. HMK assignments depend only on the group, workloads and Q, so the same assignments work at all five scales. Movement time, waiting time and transition energy scale together.
- **C** counts how many feasible Q values reach at least 99% of the best lifetime in each baseline scenario. These values need not be consecutive.
- **D** averages the within-scenario lifetime ratios for fixed Q values from 2 to 12, separating equal and unequal starting energies.

## Inputs and timing

A [Scenario](../model.py) contains starting energy in joules, position power in watts, an N × N travel-time matrix in seconds, nominal duration in seconds, and a travel multiplier $\mu$. Drone i starts at position i. A row of a schedule assigns each position exactly once. Indexing starts at zero.

For a move from position $u$ to $v$ taking $t$ seconds, the whole team waits for the slowest transfer, which takes $D$ seconds. Energy charged to this drone is

$$
\mu\,t\,(c_u+c_v)/2 + (D-t)c_v.
$$

Early arrivals hover at the destination. A drone that stays put hovers throughout the transition. The mission clock includes transition time. Equal hover times are computed only after deducting all travel and wait costs. Infeasible choices are omitted from the Q scan. The demo uses $\mu=1.1$ and the benchmark uses $\mu=1.5$.

## How to read a schedule

In [demo.py](../demo.py), the three consecutive position rows are [0, 1, 2], [1, 0, 2], and [1, 2, 0]. Each column follows one drone. All three visit the 420 W position once. B uses 4,400 J on each move, leaving 71,200 J for hovering. Dividing by the sum of the three powers, 1,180 W, gives about 60.34 seconds per segment. Adding two 10-second transitions yields 201.02 seconds.

[Trade-off Q](../heuristic.py) ranks drones by energy and positions by power. The first rank whose energy-to-power ratio is at most the last rank's starts the rotating group. Earlier ranks remain assigned after initial positioning. If only the last rank qualifies the algorithm uses one segment. For a rotating group, let $k=c_{max}/\bar c$, let $\bar e$ denote mean initial energy, and let $A$ bound one drone's energy cost in one transition, including waiting. For $A>0$ the choice is

$$
Q=\max\left(1,\operatorname{round}\left(\sqrt{k^2+k\bar e/A}-k\right)\right).
$$

The implementation uses an algebraically equivalent expression to avoid cancellation. With zero transfer cost it uses the size of the rotating group. A custom scenario can exhaust a battery before the chosen plan is complete. In that case schedule() raises ArithmeticError. Use sweep() to inspect feasible alternatives.

## Synthetic benchmark

[scenarios.py](../scenarios.py) samples 256 free sites on a 100 m × 100 m map with eight rectangular obstacles. Eight-neighbor A* on a 2 m grid supplies the travel times at 5 m/s. Diagonal corner cutting is disabled. The random seed is 20261215. The stored [input arrays](../data/simulation.npz) contain the grid, coordinates, time matrix and sampled cases. To regenerate them in a separate location, call generate() with a pathlib.Path argument.

| Axis | Levels | Held fixed | Unequal battery range |
|---|---|---|---|
| number | 3, 5, then 10 through 100 in steps of 10 | 20 min nominal duration | 620–820 kJ |
| energy | 10 through 120 min in steps of 10 | 20 drones | ±25% of nominal energy |

Each of the 24 levels uses 20 trials. Each trial pairs equal and unequal starting energies on identical positions and powers. Positions draw 400–800 W. Nominal energy is 600 W times the nominal duration in seconds. This produces 960 cases. Each case runs the following six policies.

| Policy | Action |
|---|---|
| Fixed | Maintain initial positions until first depletion. |
| Greedy_one | At each of three quarter marks, swap the upper and lower thirds by battery rank. |
| Greedy_two | Exchange the extreme pair at a growing battery gap of 50 kJ or more. |
| RM_A | At the two one-third marks, assign the three fullest batteries to the three highest-power positions. |
| HMK_HMA | Allocate by remaining workload budget, then use equal hover times. |
| MIQP_LP | Minimize variance in energy-normalized loads using visit counts, decompose counts into matchings and optimize hover times by LP. |

The [solver](../optimize.py) uses a feasible warm start. In the stored run, SCIP had a 1.5 CPU-second limit per position problem. It reported 76 optimal position objectives and 880 time limits. Four cases used the fixed-group rule. A status or gap concerns position variance only. The decomposition order affects movement costs. Run times and time-limited solutions may vary by machine. Gurobi is optional and its test is skipped if unavailable.

## Read or rerun the data

Use the tuple (axis, level, trial, mode) to join files. Mode is same or diff according to whether starting energies are equal or unequal.

| File | Contents |
|---|---|
| [bench.csv](../results/bench.csv) | One row per case and policy, including seconds, joules, elapsed milliseconds and solver diagnostics. |
| [schedules.jsonl](../results/schedules.jsonl) | One JSON object per case with both proposed plans. Each plan contains pos and hover. |
| [q_sweep.csv](../results/q_sweep.csv) | Lifetime in seconds for Q from 1 through 50 with grouping held fixed. Blank cells are infeasible. Ties select the smallest Q within 0.0000001 s. |
| [config.json](../results/config.json) | Input checksum, environment, solver and budget. |
| [summary.json](../results/summary.json) | Mean lifetime ratio, worst lifetime loss and number of exact Q matches against the scan, regenerated by figures.py. |
| [validation.json](../results/validation.json) | Energy, assignment, replay and Q-scan checks for the complete run. |

From the repository root, run the [README commands](../README.md#run-the-experiments). The validator requires a full 960-case directory. It recomputes the scan using a batched implementation and plays back the saved assignments in time order. A successful validation establishes consistency and feasibility, without certifying solver optimality.
