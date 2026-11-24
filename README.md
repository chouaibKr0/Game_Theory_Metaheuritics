This is project 1 on Game Theory class, and it on game theory for metaheuritics as documented in `Docs/Projet IVM2_2026.pdf`. 

The host algorithm of choice in other word our selected metaheuristic is **Differential Evolution**. More specifically an ***Leaders guided*** version of it. DE have simple math and simple rules makeing it soutable for our study. 

Metaheuritics are gloable optimisers often used in complex problem that are very often niether convex nor defrentiable nor smooth. They aim at finding a good local optima or hopefull a gloable one, in a reaseanble amount of time. Thus the balance between exploration and exlotation, and not being traped in local optimums (esspacily bad ones) are important concerns in this kind of optimizers. 

We want to study whether introducing game theory dynamics by formally redesigning metaheuristics search as some strategic interactions will yiled an improvment in results (covergence to better optimums) or convergence speed.

**What Kind Of Game We Are Implementing**
Follower Leader-Choice Game (Crowding / Congestion Over Leaders)
- Players: Follower individuals (or non-leader population members).
- Strategies: Pick which leader/group $k \in \{1, \dots, K\}$ to follow for the current generation's mutation step.
- Payoff intuition: Higher leader quality attracts followers, but more followers crowding the same leader lowers marginal payoff (overlapping search steps, redundant evaluations, or over-crowding a niche).
- Dynamics / Solution concept: Best-response or strategy-update dynamics toward a pure/mixed equilibrium (or Nash/congestion-style balance), naturally spreading followers across leaders instead of collapsing onto one.