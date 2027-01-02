---
title: From MDPs to Chebyshev Collocation
---

# From MDPs to Chebyshev Collocation: a Map of Methods

This page is the theory companion to the case studies. It builds the general picture first —
Markov decision processes, the Bellman equation, and how it is solved — and then specialises
to the setting ChebyshevSharp targets: a finite-horizon problem on a continuous state, solved
by Chebyshev collocation. Along the way it places four ways of representing a value function
(basis functions, regression, neural networks, and discretisation) on a single axis, and gives
a direct comparison of Chebyshev collocation against finite differences.

The worked numbers and the runnable harness live in the
[American Option Dynamic Chebyshev Case Study](american-option-dynamic-chebyshev.md); read this
page first for the *why*, then that page for the empirical study.

The five parts move from the general problem to the specific method:

1. [Infinite-horizon MDPs on discrete states](#part-1--the-general-problem-infinite-horizon-mdps-on-discrete-states) — the vocabulary and the Bellman equation.
2. [How that equation is solved](#part-2--solving-it-the-bellman-operator-contraction-value-and-policy-iteration) — the Bellman operator, contraction, value iteration, policy iteration.
3. [The finite-horizon, continuous-state case](#part-3--finite-horizon-continuous-state-why-the-table-dies) the option lives in, and why it cannot be tabulated.
4. [Four ways to represent the value function](#part-4--representing-the-value-function-four-families) — basis functions, regression, neural networks,
   discretisation — and a finite-difference-versus-collocation comparison.
5. [Which method to reach for](#part-5--comparing-the-methods), on three axes: dimension, known model, and smoothness.

If you already know the Bellman recursion, start at Part 3, then go to the
[solver guide](continuous-state-dynamic-programming.md).

## Notation and conventions

A **Markov decision process** (MDP) [1] is a tuple $(\mathcal S, \mathcal A, P, r, \gamma)$: a state
space $\mathcal S$, an action space $\mathcal A$, a transition law $P(s'\mid s,a)$, a reward
$r(s,a)$, and a discount factor $\gamma\in(0,1]$. A **policy** $\pi$ maps each state to an action.
The defining property is *Markovianity*: the next state depends on the present state and action
only, not on the path that reached it.

Two value functions recur throughout, and the rest of the page assumes the distinction:

- The **state-value** $V^\pi(s)$ is the expected discounted reward of *following policy $\pi$
  from state $s$ onward*.
- The **action-value** $Q^\pi(s,a)$ is the expected discounted reward of *taking action $a$ for
  one step and then following $\pi$*. It scores actions directly: the greedy policy chooses the
  action with the larger $Q$. Writing $V^\star$ and $Q^\star$ for the *optimal* value functions, the
  optimality relations are $V^\star(s)=\max_a Q^\star(s,a)$ and $\pi^\star(s)=\arg\max_a Q^\star(s,a)$.

"Prediction" means evaluating a
*fixed* policy ($V^\pi$); "control" means finding the best policy ($V^\star$). These are different
problems with different machinery, and conflating them is the first source of confusion this page
removes.

## Part 1 — The general problem: infinite-horizon MDPs on discrete states

Start with the cleanest case: finitely many states, infinitely many time steps, discount
$\gamma<1$. Consider a machine-maintenance process with condition states
$\mathcal S=\{1,2,3\}$ (new, worn, failed) and actions $\mathcal A=\{\text{operate},\text{replace}\}$.
Operating earns a reward that falls as the machine wears and moves it stochastically toward higher
wear; replacing pays a cost and resets the condition to state $1$. Everything is a finite table:
$P$ is a stack of $3\times 3$ stochastic matrices, $r$ is a $3\times 2$ array.

The value of a fixed policy $\pi$ satisfies the **Bellman expectation equation**

$$
\begin{aligned}
V^\pi(s) &= r(s,\pi(s))\\
&\quad + \gamma \sum_{s'} P(s'\mid s,\pi(s))\, V^\pi(s'),
\end{aligned}
$$

which, with finitely many states, is a linear system $V^\pi = r^\pi + \gamma P^\pi V^\pi$ — solvable
exactly by the matrix inverse $V^\pi = (I-\gamma P^\pi)^{-1} r^\pi$. The *optimal* value satisfies
the **Bellman optimality equation** [2]

$$
\begin{aligned}
V^\star(s) &= \max_{a}\Bigl[\, r(s,a)\\
&\quad + \gamma \sum_{s'} P(s'\mid s,a)\, V^\star(s') \,\Bigr],
\end{aligned}
$$

which is *not* linear: the $\max$ couples a hidden combinatorial choice of which action is active
at each state. The optimality principle — *acting greedily with respect to $V^\star$ is optimal* —
is a statement about $V^\star$, not an algorithm; the work is in obtaining $V^\star$.

The reason this discrete problem is exactly solvable is **enumerability**, not any special property
of the Bellman equation. The equation is identical in the continuous case; what changes later is the
*representation* of $V$, not the recursion.

## Part 2 — Solving it: the Bellman operator, contraction, value and policy iteration

**Definition 2.1 (Bellman operator).** $\mathcal T$ maps one value function to the
next by applying the optimality update once:

$$
\begin{aligned}
(\mathcal T V)(s) &= \max_a\Bigl[\, r(s,a)\\
&\quad + \gamma\sum_{s'} P(s'\mid s,a)\,V(s')\,\Bigr],
\end{aligned}
$$

so that $V^\star$ is the **fixed point** $V^\star = \mathcal T V^\star$. With $\gamma<1$, $\mathcal T$
is a **$\gamma$-contraction** in the supremum norm,

$$
\lVert \mathcal T V_1 - \mathcal T V_2 \rVert_\infty \le \gamma\,\lVert V_1 - V_2 \rVert_\infty ,
$$

so the Banach fixed-point theorem guarantees a *unique* $V^\star$ and geometric convergence of the
iterates: $\lVert V_m - V^\star\rVert_\infty \le \gamma^{\,m}\lVert V_0 - V^\star\rVert_\infty$.

Two algorithms find the fixed point:

- **Value iteration** applies $\mathcal T$ repeatedly. It inherits the contraction's geometric but
  *asymptotic* convergence — it approaches $V^\star$ at rate $\gamma$, and you stop at a tolerance.
- **Policy iteration** alternates two cleaner steps: *evaluate* the current policy exactly
  (the linear solve $V^\pi=(I-\gamma P^\pi)^{-1}r^\pi$) and *improve* it greedily,
  $\pi'(s)=\arg\max_a Q^\pi(s,a)$. Because there are finitely many policies and each improvement is
  strictly better until none exists, policy iteration **terminates exactly in finitely many steps**
  (keep the current action on ties).

The two convergence guarantees are different in kind: value iteration converges by *contraction*
(Banach, asymptotic); policy iteration converges by *finite termination* (a finite policy set climbed
monotonically). Value iteration is the special case of policy iteration whose evaluation step is
truncated to a single sweep (generalised policy iteration [3]). On the machine-maintenance example,
value iteration re-sweeps all three states toward $V^\star$ until the change is small enough, whereas
policy iteration alternates a $3\times3$ linear solve with a greedy switch and halts the moment no
state's best action changes.

Both algorithms exist because the infinite horizon makes the problem **cyclic**: a state can recur
($s_1\to s_2\to s_1$), so $V$ references itself and a fixed point is unavoidable. The next part removes
exactly this property.

## Part 3 — Finite horizon, continuous state: why the table dies

Two changes take us from Part 2 to the option setting, and they are independent.

**Finite horizon makes the problem acyclic.** With a terminal time $N$ and a known terminal value
$V_N$, augment the state with time, $x=(i,S)$. Time only moves forward, so the dependency graph is a
directed acyclic graph and the optimality recursion solves in one ordered pass — *backward induction* [4]:

$$
\begin{aligned}
V_i(S) &= \max_a\Bigl[\, r + \gamma\, \mathbb{E}\!\left[V_{i+1}(S')\mid S,a\right]\Bigr],\\
i &= N-1,\dots,0,\quad V_N \text{ given.}
\end{aligned}
$$

Backward induction *is* value iteration, specialised to a finite horizon: the terminal anchor $V_N$
replaces the role of the Banach fixed point, and the acyclic time graph collapses the
iterate-to-tolerance loop into exactly $N$ sweeps. There is no contraction argument and no convergence
check — the recursion simply terminates. This is why a finite-horizon American option, though governed
by a Bellman equation, needs neither value iteration to a fixed point nor the Banach theorem.

**Continuous state makes the table impossible.** When $S$ ranges over an interval, there are infinitely
many states, and you cannot store one number per state. The only escape is to **represent** $V_i$ with
finitely many parameters and let that representation generalise across the continuum. The transition
law decides only how $\mathbb{E}[V_{i+1}(S')\mid S]$ is computed: with two possible shocks, as in the
[portfolio example](continuous-state-dynamic-programming.md#example-1-dynamic-asset-allocation), it is
a weighted sum; under the option model below it is an *integral* against a density. Either way it needs
$V_{i+1}$ at states no table holds. That — not ignorance of the law, and not the absence of a fixed
point — is what forces an approximation. What has no closed form is the *recursive* value, because the
$\max$ introduces an endogenous switching boundary located only by a transcendental crossing.

**Optimal stopping is the minimal instance.** An optimal-stopping problem is the minimal non-trivial
MDP with a terminal action: two actions, *exercise* (absorbing) and *continue*. From here the abstract
discount specialises to the financial factor $\gamma = e^{-r\Delta t}$, with $r$ the risk-free rate and
$\Delta t$ the step length (so $r$ no longer denotes a reward). One action-value is free:
$Q_i(S,\text{exercise}) = h(S)$, the payoff, known exactly ($\max(K-S,0)$ for a put). The other is the
only unknown.

**Definition 3.1 (Continuation value).** $C_i(S)$ is the discounted expected value of waiting one step
and acting optimally from then on:

$$
\begin{aligned}
C_i(S) &:= e^{-r\Delta t}\,\mathbb{E}\!\left[V_{i+1}(S')\mid S\right]\\
&= Q_i(S,\text{continue}).
\end{aligned}
$$

So $V_i(S)=\max\bigl(h(S),C_i(S)\bigr)$, and $C_i$ is smooth.

**Definition 3.2 (Exercise boundary).** $B_i$ is the spot where the $\arg\max$ flips, $C_i(B_i)=h(B_i)$.
It is the moving kink in $V_i$ that later limits spectral accuracy.

<figure>

![Payoff and value of waiting for spots 70 to 110. They cross at spot 81.97: exercise below it, wait above it.](../images/american-boundary-light.svg)
![Payoff and value of waiting for spots 70 to 110. They cross at spot 81.97: exercise below it, wait above it.](../images/american-boundary-dark.svg)

<figcaption>Figure 1. The put today. Exercise where the payoff is above the value of waiting. The value of waiting is smooth; the larger of the two bends at the boundary.</figcaption>
</figure>

Pricing the option is therefore exactly the problem of *representing the smooth $C_i$* inside backward
induction.

## Part 4 — Representing the value function: four families

All four methods below run the *same* backward recursion. They differ only in four choices: the
function family used for $C_i$, where the fit targets come from, whether the transition law is used,
and what smoothness is assumed. The data are not the teacher; the Bellman equation is the teacher —
every method is a way to carry its solution across a continuum.

### (a) Basis functions: Chebyshev collocation

Write the continuation value (Definition 3.1) as a finite Chebyshev expansion on $n$ fixed nodes in a
spot range $[L,H]$,

$$
\begin{aligned}
C_i(S) &\approx \sum_{k=0}^{n-1} a_k\,\phi_k(S),\\
\phi_k(S) &= T_k\!\left(\frac{2S-L-H}{H-L}\right),
\end{aligned}
$$

where the fraction scales the range to $[-1,1]$. Fix the coefficients by forcing the polynomial through
the model-computed values at the nodes — a **square** linear solve $\Phi a = b$ with the collocation
matrix $\Phi_{jk}=\phi_k(S_j)$, *interpolation* rather than regression [5, 6]. ChebyshevSharp uses Type-I Chebyshev nodes (the roots of
$T_n$ scaled to $[L,H]$, no endpoints; see [Mathematical Concepts](concepts.md)). The node locations
never move across steps; only the values on them change as time-to-maturity changes.

*Why it helps.* Forcing a high-degree polynomial through equispaced points oscillates wildly near the
ends (Runge's phenomenon); Chebyshev nodes cluster toward the endpoints and tame this (their Lebesgue
constant grows only logarithmically [7]). For a function analytic in a Bernstein ellipse, the interpolation
error then decays *geometrically*, $O(\rho^{-n})$, where $\rho$ measures the distance to the nearest
singularity — spectral accuracy. In the case study, $201$ nodes resolve the continuation value to five
digits. Because the representation is a polynomial,
Delta and Gamma are available analytically at any spot, with no re-differencing.

**Two node sets in two dimensions.** A persistent ambiguity is worth settling before anything else:
there are two distinct grids, in two distinct roles.

| Node set | Dimension | Role |
| --- | --- | --- |
| Chebyshev nodes ($201$ in the case study) | state / spot $S$ | collocation points that *build* the interpolant $C_i(S)$ |
| Quadrature nodes ($32$ on each side of the kink) | shock $Z$ | quadrature points that *evaluate the expectation* at one Chebyshev node |

The per-step work is an outer loop over Chebyshev nodes and an inner loop over quadrature nodes.

#### The compute-once transition kernel

The conditional expectation has structure that can be precomputed. Suppose the next-step value is
already a Chebyshev expansion, $V_{i+1}(S)=\sum_k c_k \phi_k(S)$. Because expectation is linear, push it
through the sum:

$$
\begin{aligned}
&Q_i(S_j,\text{continue})\\
&\quad= e^{-r\Delta t}\,\mathbb{E}\!\left[V_{i+1}(S')\mid S_j\right]\\
&\quad= e^{-r\Delta t}\sum_k c_k\,\mathbb{E}\!\left[\phi_k(S')\mid S_j\right]\\
&\quad= \sum_k \Gamma_{jk}\,c_k.
\end{aligned}
$$

**Definition 4.1 (Transition kernel).** $\Gamma$ holds the discounted one-step expectation of each basis
polynomial from each node:

$$
\Gamma_{jk} := e^{-r\Delta t}\,\mathbb{E}\!\left[\phi_k(S')\mid S_j\right].
$$

The entire expectation step collapses to one matrix–vector product, $Q_{\text{continue}}=\Gamma c$.
The next spot $S'$ can leave $[L,H]$, where $\phi_k$ grows explosively. Read $\phi_k$ at the nearest edge
there, as the case study does for the continuation value.

*Why $\Gamma$ is computed once and reused.* $\Gamma_{jk}$ depends only on the fixed node $S_j$, the
fixed basis polynomial $\phi_k$, and the one-step law $S_j\to S'$. Under constant $\Delta t$ and
time-homogeneous dynamics (geometric Brownian motion, local volatility $\sigma(S)$, one-dimensional
Lévy models), that law is the *same* distribution at every step — it carries no calendar-time
index and no payoff. Hence $\mathbb{E}[\phi_k(S')\mid S_j]$ is literally the same number at step $70\to71$
as at step $1\to2$. $\Gamma$ encodes only dynamics and grid, so one matrix serves every backward step
*and* every contract (any strike, maturity, or revaluation with the same $\Delta t$ and range),
amortising across the whole risk loop.
Multi-factor models such as Heston use the same construction on a tensor Chebyshev grid, with the
scalar node $S_j$ replaced by a multi-index node; the reuse argument is unchanged.

*Why it is cheap.* The expensive work — filling the $n\times n$ matrix, roughly $n^2$
quadratures against the known density — happens once; it is the only place the model is touched. Each
online step is then $Q_{\text{continue}}=\Gamma c$ (a dense $O(n^2)$ matrix–vector product), the exercise
decision $V=\max(h,Q_{\text{continue}})$ ($O(n)$, pointwise), and a transform back to coefficients for the
next step ($O(n\log n)$, a DCT). There is no linear solve, no PDE projection, and no re-integration.
Finite differences, by contrast, pay a (tridiagonal) solve plus an early-exercise projection at every step.

*Coordinate systems.* Node values $v_j$ (heights at the nodes) and coefficients $c_k$ (amounts of each
basis polynomial) describe the same curve in two bases. $\Gamma$ must act on *coefficients*, because
$\mathbb{E}[\phi_k\mid S_j]$ multiplies "how much $\phi_k$ is present," which is $c_k$, not the height $v_j$.
One may keep the moment matrix $\Gamma_{\text{mom}}:=\Gamma$ (which already carries the discount
$e^{-r\Delta t}$, by Definition 4.1) acting on $c$ and convert with a DCT each step, or fold the
conversion in: the fused operator $\Gamma_{\text{node}} = \Gamma_{\text{mom}}\,\Phi^{-1}$ acts directly
on node values $v=\Phi c$, with the values-to-coefficients transform $\Phi^{-1}$ baked in. These are two
factorisations of one operator, and the discount $e^{-r\Delta t}$ appears exactly once, inside
$\Gamma_{\text{mom}}$.

*Why re-interpolation is unavoidable.* The kernel machinery lives in coefficient space, but the
exercise decision is a pointwise $\max$ that kinks $V$ and destroys the polynomial structure $\Gamma$
needs as input. Each step therefore applies the $\max$ in node space, then transforms back to fresh
coefficients. The linear dynamics live in coefficient space, the non-linear $\max$ in node space, and
the DCT carries between them. Non-smoothness here is a bounded cost (a reduced convergence rate and more
sensitive Greeks near the boundary), not a validity failure — interpolation through $n$ finite values
always exists.

> **Scope.** The precomputed-$\Gamma$ offline/online split above is the algorithm of Glau, Mahlstedt &
> Pötz (2019) [8]. ChebyshevSharp's case study implements the same underlying idea — Chebyshev interpolation
> of the continuation value in a backward recursion with the $\max$ applied exactly — using the more
> direct variant: it integrates $V_{i+1}$ (the full value, including the $\max$) at every step, with a
> separate quadrature rule on each side of the exercise boundary, rather than precomputing a $\Gamma$ of basis-polynomial moments. The
> derivation explains why the kernel form is the efficient target; it is not a claim that the library
> currently builds $\Gamma$.

### (b) Regression: Longstaff–Schwartz (LSM)

The same Chebyshev (or monomial) basis can be used [9], but with the targets generated by Monte Carlo
simulation rather than quadrature, and the fit done by *overdetermined least squares* on in-the-money
paths. Because simulated targets are noisy, the coefficients are obtained by regression, which averages
the noise out; interpolation would reproduce it faithfully, which is fatal. The rule of thumb is exact:
*clean targets are interpolated, noisy targets are regressed*. LSM is **model-free** in the operative
sense — swap geometric Brownian motion for Heston or Merton and the algorithm is unchanged; it only
needs a simulator, not the density. It is the method of choice when the law is unknown or the state is
high-dimensional and path-dependent.

### (c) Neural networks: deep optimal stopping / fitted-Q

Replace the polynomial basis with a neural network $V_\theta$ and fit $\theta$ by stochastic gradient
descent on sampled targets — LSM's regression step with a universal approximator in place of the basis.
This is the high-dimensional, unknown-model end of the spectrum: it needs no smoothness and scales to
many factors, but is data-hungry and forfeits the convergence and error guarantees the other families
carry. The reference point in this lineage is Becker, Cheridito & Jentzen (2019), "Deep optimal
stopping" [10]. ChebyshevSharp does not implement a neural representation; it is included here to complete
the structure-versus-flexibility axis.

### (d) Discretisation: finite differences

Finite differences fit a *low-order* polynomial through a few *local* neighbours — a three-point stencil
is a parabola through a point and its two neighbours — and discretise the *differential* (PDE) form of
the problem rather than the *integral* form. Each step is a (tridiagonal) linear solve plus an
early-exercise projection. This is the mature, robust choice and is exactly what the case study uses for
its trusted oracle (a QLNet grid of $1{,}600$ spot points and $1{,}460$ time steps).

### Chebyshev collocation versus finite differences

Both methods fit a polynomial through grid values and read derivatives or expectations off it; they sit
at opposite extremes of that single idea, and both require a known transition law.

| | Finite differences | Chebyshev collocation |
| --- | --- | --- |
| Polynomial | many local, low-order stencils | one global, high-order interpolant |
| Coupling | local (a point hears its neighbours); sparse, banded | global (every node couples); dense |
| Convergence | algebraic, $O(h^p)$ — each halving of the spacing buys a fixed factor $2^{-p}$ | spectral, $O(\rho^{-n})$ for smooth functions |
| Form discretised | differential (PDE), needs a per-step solve | integral (expectation), a per-step matrix–vector product |
| Greeks | re-difference the grid | analytic from the polynomial |
| Node count (this problem) | $1{,}600$ spot points, $1{,}460$ time steps | $201$ nodes, $73$ exercise dates |
| Robust to kinks | yes | no — needs smoothness, hence the smooth/non-smooth split |

The objection that collocation is "just a simplified finite-difference grid" inverts the relationship:
both share the skeleton of *discretise the state and iterate the Bellman recursion backward*, but
collocation is the higher-order, globally coupled method on that skeleton, and it solves an integral
rather than a differential equation — the opposite of simplified. The shared skeleton is also why trees, finite differences, and collocation are
relatives, not the same method. The smooth/non-smooth split is not a convenience but the precondition
that makes spectral accuracy attainable: the American payoff's kink lies on the interval and collapses
the Bernstein ellipse, so the method interpolates only the smooth continuation value and keeps the
non-smooth $\max$ exact and outside the polynomial.

## Part 5 — Comparing the methods

The four families answer one question — how to represent $C_i$ inside backward induction — and trade
structure for flexibility:

| Method | Representation | Targets | Needs known model? | Smoothness used | Convergence | Behaviour as dimension grows | Deterministic? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Finite differences | local stencils | PDE coefficients | yes | low-order | algebraic | grid cost $n^d$ | yes |
| Regression (LSM) | basis least-squares | simulated paths | no | none required | $O(1/\sqrt M)$ | scales well | no |
| Neural network | network weights | simulated paths | no | none required | problem-dependent | scales well | no |
| Chebyshev collocation | global polynomial | quadrature on known density | yes | exploited (spectral) | spectral for smooth | tensor cost $n^d$ | yes |

A decision rule on three axes follows directly:

- **Known model, low-dimensional, smooth continuation** — Chebyshev collocation. Spectral accuracy and
  analytic Greeks for very few parameters.
- **Known model, but a genuine PDE / non-smooth or local-in-calendar-time** — finite differences. Mature
  and robust where the smoothness precondition fails.
- **Unknown model or high-dimensional** — regression (LSM) or a neural network. Sampling buys
  model-agnosticism and dimensional reach at the cost of noise and lost guarantees.

The empirical payoff lives in the
[American Option Dynamic Chebyshev Case Study](american-option-dynamic-chebyshev.md), which prices a
one-dimensional put with 73 exercise dates and reports, on the same contract, a QLNet finite-difference
reference ($6.0823$), Longstaff–Schwartz ($6.1415$, standard error $0.066$), an LSPI reinforcement-learning
baseline [11] ($5.9002$), and the Dynamic Chebyshev solver ($6.0823$), the last evaluating price, Delta, and
Gamma in microseconds after a $201$-node build. That evidence covers
the regime where this page's argument is sharpest — known model, one dimension, smooth continuation. The
neural-network row and the high-dimensional cells above are reasoned from the methods' structure rather
than measured here; ChebyshevSharp has no neural implementation, and the dimensional-scaling claims for
collocation are addressed by the [Tensor Train](tensor-train.md) compression rather than by a dense grid.

## References

Full entries are on the [Citations](citations.md) page.

1. Puterman (1994). *Markov Decision Processes*.
2. Bellman (1957). *Dynamic Programming*.
3. Sutton & Barto (2018). *Reinforcement Learning: An Introduction*.
4. Bertsekas (2017). *Dynamic Programming and Optimal Control*, Vol. I.
5. Judd (1998). *Numerical Methods in Economics*.
6. Miranda & Fackler (2002). *Applied Computational Economics and Finance*.
7. Trefethen (2013/2019). *Approximation Theory and Approximation Practice*.
8. Glau, Mahlstedt & Pötz (2019). "A New Approach for American Option Pricing: The Dynamic Chebyshev Method."
9. Longstaff & Schwartz (2001). "Valuing American Options by Simulation: A Simple Least-Squares Approach."
10. Becker, Cheridito & Jentzen (2019). "Deep Optimal Stopping."
11. Lagoudakis & Parr (2003). "Least-Squares Policy Iteration."
