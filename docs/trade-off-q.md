# How Trade-off Q chooses the number of segments

[Project home](../README.md) · [中文推导](trade-off-q.zh-CN.md) · [Paper](https://ieeexplore.ieee.org/document/10738474/)

**How can we choose the number of segments before we know which drone will run out first?** A drone with a small battery might spend most of its time in a low-power position. A better charged teammate might move more often and run out first. Finding the bottleneck requires a schedule, and building that schedule starts with choosing $Q$.

Consider four drones with 900, 800, 700 and 600 kJ. Before scheduling, the formula uses the mean of 750 kJ and gives **8.872 segments**. Once we schedule nine segments, we discover that the drone starting with 700 kJ runs out first. Substituting its energy gives **8.797 segments**. Both estimates round to **9**.

Why is the difference so small? We will first find the number **10** without identifying the bottleneck. Then we will see why the formula adjusts it downward and where the battery estimate enters that adjustment.

![Five estimates of bottleneck energy give the same coefficient ratio of 100 and round to nine segments.](../results/cancellation.png)

## 1. Start with one drone’s energy budget

Suppose the entire swarm rotates as one group. $Q$ counts **hover segments**. A drone may have to move into position before a segment, including the first. It can also keep its position across segments, so nine segments need not require nine moves.

| Symbol | Meaning | Four-drone example |
|---|---|---|
| $e_i$, $E$ | Starting energy of drone i and of the whole swarm | 900, 800, 700, 600 kJ, totaling 3,000 kJ |
| $c_j$, $C$ | Hover power of position j and of all positions together | 600, 600, 420, 380 W, totaling 2,000 W |
| $c_{\max}$ | Power of the most demanding position | 600 W |
| $z=e_{i_\delta}$ | **Initial** energy of the first drone to run out | Its identity is unknown before scheduling |

### What if all batteries ran out together?

Set travel aside for a moment. If every drone used its last joule at the same instant, the reference lifetime would be

$$
T_{\mathrm{ref}}=\frac{E}{C}
=\frac{3{,}000{,}000\ \mathrm{J}}{2{,}000\ \mathrm{W}}
=1{,}500\ \mathrm{s}.
$$

With $Q$ equal hover segments, each would last $T_{\mathrm{ref}}/Q$ seconds. Let $W_i$ be the sum of the position powers we want to assign to drone i across those segments. To spend exactly its starting energy $e_i$, we need

$$
W_i\frac{T_{\mathrm{ref}}}{Q}=e_i
\quad\Longrightarrow\quad
W_i=\frac{Qe_i}{T_{\mathrm{ref}}}=Q\frac{e_i}{E}C.
$$

This is the **workload budget** used by HMK. Its unit is watts because we added up powers. Multiplying by the common segment duration converts it to joules. The budgets sum to $QC$, exactly the workload available across all positions and segments.

For example, the drone with 700 kJ owns $7/30$ of the energy. With nine segments, its budget is $9\times(7/30)\times2{,}000=4{,}200$ W.

### Two things change when we build a schedule

First, travel and waiting consume energy $M_i$. Second, a drone must take a whole position for each segment, so its assigned powers may sum to a value $h_i$ different from its budget. Write $\Delta_i=h_i-W_i$.

HMA gives every segment the same hover duration. Drone i can afford at most $(e_i-M_i)/h_i$ seconds per segment. The swarm takes the smallest of these values. Write $\delta$ for the bottleneck drone $i_\delta$ in subscripts and $D$ for the total time spent in transitions. For a feasible schedule,

$$
T=D+Q\frac{z-M_\delta}{h_\delta}.
$$

Subtract the transition time already counted in the mission clock, then divide by the reference lifetime. Substitute $h_\delta=W_\delta+\Delta_\delta$ and $W_\delta=Qz/T_{\mathrm{ref}}$.

$$
\begin{aligned}
\frac{T-D}{T_{\mathrm{ref}}}
&=\frac{Q(z-M_\delta)}{T_{\mathrm{ref}}(W_\delta+\Delta_\delta)}\\
&=\frac{1-M_\delta/z}{1+\Delta_\delta/W_\delta}.
\end{aligned}
$$

**This identity is exact for a known schedule.** The numerator tells us what fraction of the battery remains for hovering. The denominator tells us how large the assigned workload is relative to the budget. We now need estimates for both quantities before we have a schedule.

## 2. Why does one cost grow with Q while the other shrinks?

### More segments allow more transfers

Let $A$ bound the energy one drone can spend moving and waiting during a single transition. The paper calls it $e^{\mathrm{cha}}_{\max}$. Including initial positioning, there are at most $Q$ occasions for a transfer, so $M_\delta\le QA$. Using this conservative allowance gives the numerator

$$
1-\frac{QA}{z}=1-aQ,\qquad a=\frac{A}{z}.
$$

In the example, any two distinct positions are ten seconds apart and the travel power multiplier is 1.5. Moving between the two 600 W positions costs $1.5\times600\times10=9{,}000$ J. Waiting in place for ten seconds costs at most 6,000 J. We therefore use $A=9$ kJ.

### One assignment becomes a smaller share of the budget

Use one assignment at $c_{\max}$ to measure how finely HMK can divide the workload. With nine segments the 700 kJ drone has a budget of 4,200 W. One 600 W assignment represents 14.29% of that budget. With 18 segments the budget doubles to 8,400 W and the same assignment represents only 7.14%.

In general, this fraction is

$$
\frac{c_{\max}}{W_\delta}
=\frac{c_{\max}E}{QzC}
=\frac{K}{Qz}=\frac{b}{Q},
\qquad K=c_{\max}\frac{E}{C},\qquad b=\frac{K}{z}.
$$

We can read $K$ as the energy needed to hold the most demanding position throughout the reference lifetime. Here it is $600\times1{,}500=900{,}000$ J, or **900 kJ**. We can calculate it before scheduling.

**Where an assumption enters.** The score below uses $c_{\max}$ as a scale for the workload deviation. If a feasible schedule satisfies $\Delta_\delta\le c_{\max}$, then together with $M_\delta\le QA$ this gives a lower bound on its hover time relative to the reference lifetime. The budget formula alone does not establish that condition for every assignment.

### Matching the paper’s notation

The paper writes the workload term as $\alpha\theta/Q$. Substituting $\alpha=W_{\max}/W_\delta=e_{\max}/z$ and $\theta=c_{\max}E/(e_{\max}C)$ gives

$$
b=\alpha\theta
=\frac{e_{\max}}{z}\frac{c_{\max}E}{e_{\max}C}
=\frac{c_{\max}E}{zC}=\frac{K}{z}.
$$

The **largest initial energy** $e_{\max}$ cancels here. The bottleneck energy $z$ remains for now. These cancellations happen at different steps.

## 3. See the square root before taking a derivative

Combine the two estimates to obtain the paper’s score for selecting a segment count. Allow the count to vary continuously over $q>0$ while keeping the candidate bottleneck and all physical inputs fixed.

$$
R_z(q)=\frac{1-aq}{1+b/q}
=\frac{1-Aq/z}{1+K/(qz)}
=\frac{z-Aq}{z+K/q}.
$$

Look at the distance from a score of one.

$$
1-R_z(q)=\frac{Aq+K/q}{z+K/q}.
$$

Both terms in the numerator now have units of joules. $Aq$ is the allowance for transfers. $K/q$ is the cost of spending one ideal hover segment in the most demanding position. **Doubling the count doubles the first term and halves the second.**

| Segment count | Transfer allowance $Aq$ | One high-power segment $K/q$ | Sum |
|---:|---:|---:|---:|
| 5 | 45 kJ | 180 kJ | 225 kJ |
| 10 | 90 kJ | 90 kJ | **180 kJ** |
| 20 | 180 kJ | 45 kJ | 225 kJ |

The product of the two terms is always $AK$. The squared difference below shows why their sum is smallest when they are equal.

$$
Aq+\frac{K}{q}=2\sqrt{AK}
+\left(\sqrt{Aq}-\sqrt{K/q}\right)^2.
$$

The numerator alone gives a first estimate.

$$
Aq=\frac{K}{q}
\quad\Longrightarrow\quad
S=\sqrt{\frac{K}{A}}=\sqrt{\frac{900}{9}}=10.
$$

**Why do we end up choosing nine?** The denominator $z+K/q$ also changes with $q$. If we decrease the count slightly from ten, the numerator barely changes near its minimum while the denominator grows. The whole fraction initially falls. Differentiating the full score tells us how far to move.

## 4. The bottleneck energy cancels after differentiation

Multiply the numerator and denominator by $q$ to remove the reciprocal before differentiating.

$$
R_z(q)=\frac{q-aq^2}{q+b}.
$$

The derivative of the numerator is $1-2aq$ and that of the denominator is 1. Expanding the quotient rule gives

$$
\begin{aligned}
R_z'(q)
&=\frac{(1-2aq)(q+b)-(q-aq^2)}{(q+b)^2}\\
&=\frac{q+b-2aq^2-2abq-q+aq^2}{(q+b)^2}\\
&=\frac{b-2abq-aq^2}{(q+b)^2}.
\end{aligned}
$$

For $A,K,z>0$, the denominator stays positive. The numerator starts at $b>0$, decreases strictly along the positive axis and eventually becomes negative. The score therefore rises and then falls, with a unique positive maximum. Set the numerator to zero and divide by $a$.

$$
b-2abq-aq^2=0
\quad\Longrightarrow\quad
q^2+2bq=\frac{b}{a}.
$$

**The key step is on the right.** The travel coefficient $a$ and the workload coefficient $b$ measure different effects, but both divide by the same drone’s starting energy. Taking their ratio moves one copy of that energy into the numerator.

$$
\begin{aligned}
\frac{b}{a}
&=\frac{K/e_{i_\delta}}{A/e_{i_\delta}}\\[3pt]
&=\frac{K}{A}\cdot
\underbrace{\frac{e_{i_\delta}}{e_{i_\delta}}}_{1}\\[3pt]
&=\boxed{\frac{c_{\max}E}{CA}}.
\end{aligned}
$$

We have yet to use the mean battery. Switching the assumed bottleneck from the 700 kJ drone to the 600 kJ drone multiplies both $a$ and $b$ by $7/6$. Their ratio stays at 100. **For a fixed set of batteries, the right-hand side is independent of which drone runs out first.** Physically replacing a battery can change total energy $E$ and therefore the ratio.

## 5. Why do we still need the mean battery?

Look back at the left-hand side. The term $2bq$ still contains $b=K/z$. Write the right-hand side as $S^2$ and add $b^2$ to both sides to complete the square.

$$
\begin{aligned}
q^2+2bq&=S^2,\\
(q+b)^2&=S^2+b^2,\\
Q_0(z)&=\sqrt{S^2+b^2}-b.
\end{aligned}
$$

Discard the negative root. The same equation tells us how large the adjustment can be. Since $S^2-Q_0^2=2bQ_0>0$, we have $Q_0<S$ and hence

$$
S-Q_0=\frac{2bQ_0}{S+Q_0},
\qquad 0<S-Q_0<b.
$$

The continuous choice lies between $S-b$ and $S$. When $S$ is much larger than $b$, knowing $S$ already gets us close. Expensive transfers or a particularly small battery can make $b$ large relative to $S$. The battery estimate then matters more.

### Finish the four-drone calculation

Before scheduling, take $\bar e=3{,}000/4=750$ kJ. This gives $b=900/750=1.2$ and

$$
Q_0(750)=\sqrt{100+1.2^2}-1.2
\approx 8.872.
$$

We can now try every possible bottleneck energy in the same formula.

| Assumed $z$ | $a=A/z$ | $b=K/z$ | $b/a$ | Continuous choice | Rounded |
|---|---:|---:|---:|---:|---:|
| 600 kJ | 9/600 | 1.500 | 100 | 8.612 | 9 |
| 700 kJ, observed bottleneck | 9/700 | 1.286 | 100 | 8.797 | **9** |
| 750 kJ, mean used before scheduling | 9/750 | 1.200 | 100 | 8.872 | **9** |
| 800 kJ | 9/800 | 1.125 | 100 | 8.938 | 9 |
| 900 kJ | 9/900 | 1.000 | 100 | 9.050 | 9 |

Every root falls between 8.5 and 9.5. Knowing the bottleneck in advance would leave the integer choice unchanged in this example. Other scenarios can cross a rounding boundary.

### Check the actual schedule

Run the [four-drone example](../cancellation.py) with [HMK-HMA](../heuristic.py). The drone starting with 700 kJ receives these nine position powers in order.

$$
420,\ 420,\ 420,\ 420,\ 600,\ 420,\ 600,\ 380,\ 600\quad(\mathrm W).
$$

They sum to 4,280 W, just 80 W above the budget we calculated in Section 1. Travel and waiting consume 37,650 J on this drone. Transitions take 50 seconds in total. Substituting the scheduled values into the exact lifetime equation gives

$$
T=50+9\times\frac{700{,}000-37{,}650}{4{,}280}
\approx 1{,}442.79\ \mathrm{s}.
$$

This shows why reading the score as a lifetime percentage would be misleading. The travel allowance was $9\times9=81$ kJ, while the drone spent 37.65 kJ. We used 600 W to represent a whole assignment, while the actual excess was just 80 W. **The formula selects a count. The schedule determines the lifetime.**

To check the numbers yourself, run this Python snippet from the repository root with NumPy installed.

~~~python
import numpy as np
from cancellation import four_drones
from heuristic import schedule
from model import costs

s = four_drones()
group, positions, hover, result = schedule(s)
i = np.argmin(result.remaining)
dt, energy = costs(s, positions)
powers = s.c[positions[:, i]]

print(group.q, s.e[i] / 1000)  # 9, 700 kJ
print(powers.tolist())
print(powers.sum(), energy[:, i].sum())  # 4280 W, 37650 J
print(dt.sum(), round(result.lifetime, 2))  # 50 s, 1442.79 s
~~~

## 6. Why does the code look different?

Let $\bar c=C/N$ be the mean position power of the rotating group. With $z=\bar e=E/N$,

$$
b=\frac{K}{\bar e}
=\frac{c_{\max}E}{C}\frac{N}{E}
=\frac{c_{\max}}{\bar c}=k,
\qquad S^2=\frac{k\bar e}{A}.
$$

The continuous solution has two equivalent forms. Multiplying by the conjugate gives the second form, which avoids subtracting nearly equal floating-point values.

$$
\begin{aligned}
Q_0&=\sqrt{k^2+k\bar e/A}-k\\
&=\frac{k\bar e/A}{\sqrt{k^2+k\bar e/A}+k}.
\end{aligned}
$$

The [classify function in heuristic.py](../heuristic.py) uses the second form and calls $A$ `max_cost`. It rounds to the nearest integer and keeps at least one segment.

$$
Q_{\mathrm{trade}}=\max(1,\operatorname{round}(Q_0)).
$$

Rounding is an implementation choice. To maximize the score over positive integers, compare the valid integers immediately below and above the root, keeping one as the minimum. Comparing actual lifetimes requires building and evaluating the corresponding schedules.

If only some drones rotate, the code computes $\bar e$ and $k$ within that group and estimates $A$ from the whole map to cover initial positioning. When no rotation is needed it chooses one segment. If transfers are free, the positive-root formula no longer applies and the code uses the size of the rotating group.

## 7. How sensitive is the choice to an error in battery energy?

Hold $K$ and $A$ fixed and vary only the estimate $z$. From $b=K/z$ we have $\mathrm db/\mathrm dz=-b/z$. Differentiate both sides of the stationary-point equation.

$$
\begin{aligned}
2Q_0\frac{\mathrm dQ_0}{\mathrm dz}
+2b\frac{\mathrm dQ_0}{\mathrm dz}
+2Q_0\frac{\mathrm db}{\mathrm dz}&=0,\\
\frac{z}{Q_0}\frac{\mathrm dQ_0}{\mathrm dz}
&=\frac{b}{Q_0+b}
=\frac{b}{\sqrt{S^2+b^2}}.
\end{aligned}
$$

The left-hand side measures the approximate percentage change in the continuous choice for a 1% change in the battery estimate. At the mean energy in our example the right-hand side is about 0.119. A 1% change in the estimate near that point therefore moves the root by about 0.12%.

This also gives us a check that needs no guess about the bottleneck. The derivative is positive, so the root increases with $z$. Substituting the smallest and largest batteries brackets every possible choice of bottleneck. If the two endpoints round to the same integer, every choice in between does too.

We checked two separate questions.

- **How much can the energy estimate change Q?** Of 960 cases, 474 had unequal starting energies with the whole swarm rotating. The endpoint roots spanned **0.391 segments on average** and **0.665 at most**. In 270 cases both rounded to the same integer. In the other 204 they differed by one. [Sensitivity results](../results/cancellation.json)
- **How long does the selected schedule last?** For all 960 cases, we scanned 1–50 segments under the same grouping and HMK-HMA rules, discarding infeasible schedules. The mean of the within-case lifetime ratios was **99.10%** of the scan best, with a worst observed loss of 8.91%. In 858 cases at least two distinct counts delivered 99% or more of that case’s best scanned lifetime. [Per-case scans](../results/q_sweep.csv) · [Four-panel figure](../results/why_q.png)

The first check helps explain why using the mean battery often changes the count very little. The second explains how different counts can yield similar lifetimes. The actual bottleneck may change with the schedule. The cancellation alone gives no global optimality guarantee.

Run `python cancellation.py` to regenerate the example and sensitivity results. Run `python -m unittest test_cancellation` to check the cancellation, roots and rounded counts. [Experiment guide](experiments.md) · [Project home](../README.md)
