# Design Walkthrough: Origin, Evolution, and Engineering Lessons

This document traces how the **Leader-Choice Congestion DE** repository evolved from an initial course-project concept into its current codebase. Rather than presenting final benchmark tables (covered in `reports/`), it focuses on the architectural decisions, design flaws uncovered during testing, and the iterative fixes that shaped each optimizer variant.

---

## 1. Origin and Host Metaheuristic Selection

The project began as a university assignment (*Théorie des jeux dans une Métaheuristique*, MIV, USTHB) with a clear objective: integrate a formal game-theoretic mechanism into a population-based metaheuristic and rigorously measure what the game itself contributes.

We chose two complementary building blocks:
1. **A Singleton Leader-Choice Congestion Game:** Rather than decomposing decision variables across external players or using game theory only as an offline selector, followers act as players competing over $K$ leader niches. Because congestion penalizes overcrowding ($u_i(k, \mathbf{s}_{-i}) = q_k / (1 + \alpha \tilde{n}_k)$), the stage game is an exact potential game (Rosenthal potential), guaranteeing finite-step convergence to a Pure Strategy Nash Equilibrium (PNE) via asynchronous best-response updates.
2. **Differential Evolution (DE) as the Host:** Many nature-inspired metaheuristics hard-code multi-leader hierarchies into metaphor-driven position updates, while Particle Swarm Optimization (PSO) couples attractors with velocity inertia. Canonical DE is mathematically transparent and has **no endogenous multi-leader niching mechanism**, making it an unconfounded testbed where the marginal effect of strategic leader allocation can be isolated cleanly.

---

## 2. Iterative Evolution: From Initial Concept to Current Codebase

For much of the project's development, **continuous optimization** was the primary focus, with combinatorial TSP initially treated via Random-Key encoding. Testing against baselines and ablation controls exposed several structural flaws that drove the current `v2` architecture.

### 2.1 Static Congestion Game and the "Static Decorator" Question
The initial implementation (`HybridLeaderCrowdingDE`) used scale-free, rank-based leader qualities $q_k = (K - r_k + 1)/K$. While mathematically clean, this revealed an immediate theoretical risk: under static rank qualities, the PNE follower load vector $\mathbf{n}^*(\alpha)$ is identical at every generation and across every landscape. To test whether the game was acting as a mere static decorator, we built:
- **No-game controls** (`HybridControl_Random_K5`, `HybridControl_K1`), and
- **Dynamic payoff feedback** (`HybridLeaderCrowdingDynamicDE`).

### 2.2 Catastrophic Late-Stage Collapse in the First Dynamic EMA
Our first dynamic formulation updated leader quality directly via an unanchored Exponential Moving Average (EMA) of realized follower replacement rates:
$$q_k^{(t+1)} = \max\!\left(\epsilon,\; (1 - \beta)\,q_k^{(t)} + \beta\,\text{sr}_k^{(t)}\right).$$
In late-stage convergence or rugged regions where follower improvements stall ($\text{sr}_k^{(t)} \to 0$), all leader qualities decayed toward the numerical floor $\epsilon$. Whenever a single follower stumbled onto a lucky replacement, that leader's payoff spiked relative to the floor, causing all $N$ followers to stampede onto a single leader (Shannon entropy collapsing toward $H \approx 0.01$ nats).

**Fix (Rank-Anchored Multiplicative EMA):** `HybridLeaderCrowdingDynamicDE` anchors the EMA bonus multiplicatively onto static rank quality:
$$q_k^{(t)} = q_{k,\text{static}} \cdot \left(1 + \text{EMA}_k^{(t)}\right).$$
When improvements stall ($\text{sr}_k \to 0$), $q_k^{(t)}$ relaxes gracefully back to $q_{k,\text{static}}$ instead of collapsing toward zero, eliminating entropy stampedes completely.

### 2.3 Slot-Indexed vs. Spatial-Niche EMA (`HybridNicheDynamicDE`)
In `HybridLeaderCrowdingDynamicDE`, $\text{EMA}_k$ is indexed by leader rank slot $k$, meaning reputation carries across rank swaps even when a different basin overtakes slot $k$. Although this was not the originally intended niche-level credit assignment, it proved stable in practice. To test true spatial-niche inheritance, we implemented `HybridLeaderCrowdingNicheDynamicDE`, which transfers $\text{EMA}_j^{(t-1)}$ only when a leader stays within $d_{\text{norm}} \le 0.05$ of a previous leader. Empirically, resetting $\text{EMA}=0$ on niche shifts introduced exploratory drag without offering a consistent advantage over slot-indexed `HybridDynamicDE`.

### 2.4 Missing Late-Stage Exploitation: Terminal Annealing
Early versions maintained $K = 5$ niches and reduced leader attraction ($F_{\text{lead}} = 0.5$) for 100% of the evaluation budget. Because exploitation was never phased in, hybrids avoided high-dimensional traps but hit a hard local precision ceiling (stalling near $10^{-4}$ on Ackley and $10^{-9}$ on Sphere).

**Fix:** We added an exponential **terminal annealing schedule** over the final 35% of evaluations ($\alpha \to 0$, $K_{\text{eff}} \to 1$, $F_{\text{lead}} \to F$). This was not part of the original design, yet it proved decisive: it resolved the local precision ceiling while skipping distance filtering and best-response passes in the final 35%, cutting 100D CPU overhead roughly in half.

### 2.5 Combinatorial Representation Mismatch -> Crossover-Level Discrete Variant
Evaluating TSP under Random-Key encoding ($\pi = \text{argsort}(x)$) failed severely (68%–195% gaps) because cyclic shifts and tour reversals map identical routes to distant points in $[0,1]^D$, breaking both Euclidean niching and linear vector mutation.

Driven by performance, we moved the congestion game from continuous vector arithmetic to the **crossover and representation level** (`HybridLeaderCrowdingDiscreteDE`):
- Leader filtering uses permutation-invariant undirected edge dissimilarity ($\delta_{\min} = 0.15$).
- Followers recombine with their game-assigned leader via Enhanced Edge Recombination Crossover (ERX), followed by blind topological perturbation (segment inversion/relocation) that never inspects the distance matrix inside the variation operator.

### 2.6 Methodological Bug Fix in Statistical Auditing
During verification, we discovered a sign-inversion bug in `analysis/statistical_tests.py`: it computed a two-sided Wilcoxon $p$-value and assigned the `+`/`-` verdict using `target_mean < base_mean`. On bimodal cases (such as 30D Ackley, where `DE/current-to-best/1` wins 27/30 runs by orders of magnitude while 3 trapped outliers inflate its mean), this inverted the verdict sign. We patched the pipeline to use true signed-rank sum directionality ($W^+$ vs. $W^-$) and rank-biserial effect size $r_{rb}$.

---

## 3. Role of Controls and Synthesis of Design Philosophy

All remaining components in `optimizers/` exist to test specific hypotheses without self-deception:
- `HybridControl_K1` isolates single-leader directional attraction from $K=5$ spatial niching.
- `HybridControl_Random_K5` and `HybridDiscreteControl_Random_K5` isolate $K=5$ niching + annealing/ERX from the congestion-game equilibrium solver itself.

We view neither our design nor our empirical findings as purely positive or purely negative—nor as over-engineering. Every mechanism was challenged with matched controls to verify whether it earned its complexity:
- **Multi-leader niching + terminal annealing** genuinely solves high-dimensional non-separable trapping and precision ceilings, at the expected cost of slower early contraction on smooth unimodal functions and no gain on coordinate-separable Rastrigin.
- **Representation alignment (ERX + edge dissimilarity)** is the dominant driver of combinatorial TSP performance, with the congestion game providing a bounded-cost allocation layer whose marginal edge depends on the instance and annealing regime.
