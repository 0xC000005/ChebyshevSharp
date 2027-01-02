---
title: Continuous-State Dynamic Programming
---

# Continuous-State Dynamic Programming

ChebyshevSharp includes a small continuous-state dynamic-programming layer for
finite-horizon Bellman problems. The current API is deliberately bounded:

- one continuous state variable;
- finite horizon solved by backward induction;
- a discrete action grid;
- Chebyshev collocation for each action-value branch;
- online evaluation of value, selected action, and derivatives.

This is not a full clone of QuantEcon `ContinuousDPs.jl` [1]. It is the reusable
core pattern behind the American-option case study, plus general examples for
dynamic asset allocation and stochastic growth.

## Why This Belongs In ChebyshevSharp

Many dynamic programs have a continuous state and a value function that is
smooth between decision boundaries. The expensive step is repeatedly applying
the Bellman operator:

$$
\begin{aligned}
V_i(x)&=\max_a\bigl\{r_i(x,a)\\
&\quad+\beta\mathbb{E}[V_{i+1}(X_{i+1})\mid x,a]\bigr\}.
\end{aligned}
$$

[Part 3 of the primer](from-mdps-to-chebyshev-collocation.md#part-3--finite-horizon-continuous-state-why-the-table-dies)
explains this recursion. Chebyshev collocation [2] gives a compact way to represent the
action-value functions:

$$
Q_i(x,a)\approx \sum_{k=0}^{n-1} c_{i,a,k}T_k(t),
$$

where $t$ is the state $x$ scaled from its range to $[-1,1]$.

The policy is then the action whose fitted branch is largest:

$$
\pi_i(x)=\arg\max_a Q_i(x,a).
$$

## Current API

The main types live in `ChebyshevSharp.DynamicProgramming`.

| Type | Role |
| --- | --- |
| `BellmanAction` | One discrete action, with an index, label, and optional scalar value. |
| `BellmanStepContext` | Step metadata passed into the action-value callback. |
| `FiniteHorizonBellmanProblem` | State domain, node count, action grid, terminal value, and action-value callback. |
| `FiniteHorizonBellmanSolver` | Builds Chebyshev action-value branches backward from the terminal value. |
| `FiniteHorizonBellmanModel` | Reusable solved model for online evaluation. |
| `FiniteHorizonBellmanStepSolution` | Action-value branches for one time step. |
| `BellmanEvaluation` | Value, selected action, first derivative, and second derivative. |

The action-value callback is the important user-supplied piece:

```csharp
(context, state, action, nextValue) => actionValue
```

`nextValue` is the already-solved value function for the next time step. The
solver fits one Chebyshev approximation for each action at each step, then
chooses the largest branch during evaluation.
[Program.cs](https://github.com/0xC000005/ChebyshevSharp/blob/main/examples/ContinuousStateDynamicProgramming/Program.cs)
has the full callbacks for Examples 1 and 2 below.

Because `BellmanEvaluation` always reports first and second derivatives of the
active action-value branch, `FiniteHorizonBellmanProblem` requires
`MaxDerivativeOrder >= 2`.

## Example 1: Dynamic Asset Allocation

This example treats wealth as the state and the risky-asset weight as the
action. The action grid is intentionally simple:

```csharp
BellmanAction[] allocations =
[
    new(0, "cash", 0.0),
    new(1, "balanced", 0.5),
    new(2, "risky", 1.0),
];
```

The terminal utility is $U(W)=\sqrt{W}$. At each step, the action value is the
expected next-step value under a two-state return model:

$$
\begin{aligned}
Q_i(W,w)&=\mathbb{E}\left[V_{i+1}(W')\right],\\
W'&=W\bigl((1-w)(1+r_f)\\
&\qquad+w(1+R)\bigr).
\end{aligned}
$$

The runnable code is:

```bash
dotnet run --project examples/ContinuousStateDynamicProgramming/ContinuousStateDynamicProgramming.csproj
```

Output, with the exact value beside each result:

```text
Continuous-state DP: dynamic asset allocation
Wealth | value | exact value | action | dV/dWealth
   50.0 |  7.60048 |  7.60052 | risky    |  0.07608
  100.0 | 10.74898 | 10.74876 | risky    |  0.05377
  150.0 | 13.16427 | 13.16449 | risky    |  0.04389
  200.0 | 15.20122 | 15.20104 | risky    |  0.03802
Build evaluations: 549
Lookups outside the state range: 80
```

This is the general dynamic-allocation pattern: state, action grid, transition
model, terminal utility, and policy extraction. A production allocation model
would add richer return models, constraints, transaction costs, and a larger
action grid or continuous optimizer.

## Example 2: Stochastic Growth

This example follows the computational-economics pattern used in QuantEcon-style
dynamic-programming tutorials [3]. Capital is the state, the action is a savings
rate, and productivity has two shocks.

```csharp
BellmanAction[] savingsRates =
[
    new(0, "save-20", 0.20),
    new(1, "save-40", 0.40),
    new(2, "save-60", 0.60),
];
```

With production $y=k^\alpha$, consumption $c=(1-s)y$, and next capital
$k'=\epsilon sy$, the action-value function is:

$$
\begin{aligned}
Q_i(k,s)&=\log((1-s)k^\alpha)\\
&\quad+\beta\mathbb{E}[V_{i+1}(\epsilon s k^\alpha)].
\end{aligned}
$$

The same example command prints:

```text
Continuous-state DP: stochastic growth
Capital | value | exact value | action | dV/dCapital
    1.0 | -2.62726 | -2.62727 | save-40  |  0.51901
    2.0 | -2.26750 | -2.26750 | save-40  |  0.25952
    4.0 | -1.90773 | -1.90773 | save-40  |  0.12976
    6.0 | -1.69728 | -1.69728 | save-40  |  0.08651
Build evaluations: 780
Lookups outside the state range: 0
```

The purpose is not to be a full economic model. The point is to show that the
same Chebyshev Bellman API is not tied to option exercise.

## Choose the State Range

The range must cover the states your transitions can reach, not only the states you want
to query. Outside the range, `nextValue` returns the value at the nearest edge. Only at the
last step is it your terminal function, which receives the state unchanged. Every
state beyond that edge then looks equally good. `model.ClampedLookups` counts how often
this happened while solving. A count above zero is a reason to check the answers, not
proof that they are wrong.

The growth example shows how much this matters. From capital 1, the next capital is
between 0.18 and 0.66. If the range starts at 0.5 instead of 0.05, the solver returns
`-1.36661` and `save-20`. The right answer is `-2.62727` and `save-40`.

Sometimes no range can hold every next state. In the allocation example, wealth near the
top of the range can always grow past it. The cut-off value puts a kink in the value
function, and a single polynomial spreads that error over the whole range. This is why
80 lookups fall outside the range above, and why the allocation results are off in the
fourth decimal, even at wealth 50.

Derivatives suffer more. These are the largest errors for wealth between 50 and 200, against
the exact $V(W)=c\sqrt{W}$:

| Nodes | Value | First derivative | Second derivative |
| ---: | ---: | ---: | ---: |
| `61` | `0.00025` | `0.11%` | `5.6%` |
| `121` | `0.00005` | `0.04%` | `5.2%` |
| `241` | `0.00002` | `0.03%` | `6.8%` |

More nodes improve the value but not the second derivative. Don't use the curvature of this
model for more than a rough check. The growth example has no lookups outside its range. For
capital between 1 and 6, its second derivative is within 0.15%.

If you know how the value behaves beyond the range, continue it there inside
`ActionValue`. In the allocation example, continuing it in proportion to $\sqrt{W}$
makes the same 61 nodes accurate to about `2e-8`, and the second derivative to 0.0004%.
The [American option example](american-option-dynamic-chebyshev.md#continue-the-curve-past-the-edge)
continues its value in a straight line for the same reason. Otherwise, extend the range well beyond
the states you query and check that the answers stop changing when you widen it again.

With few steps and outcomes you can also compare with the exact value, as `ExactValue` in
the example does. It follows every action and outcome, so its cost grows exponentially
with the number of steps.

## Example 3: American Option Optimal Stopping

The American-option case study is a finance example of the same pattern. Spot
is the state and the two actions are:

```text
exercise -> receive payoff h(S)
continue -> receive discounted expected future value
```

The Bellman recursion is:

$$
\begin{aligned}
C_i(S)&=e^{-r\Delta t}\,\mathbb{E}[V_{i+1}(S_{i+1})\mid S_i=S],\\
V_i(S)&=\max(h(S), C_i(S)).
\end{aligned}
$$

The case study keeps the stopping decision exact and applies Chebyshev
interpolation to the continuation function. It also splits each expectation at
the exercise boundary, where the next value function has a kink. See
[American Option Dynamic Chebyshev Case Study](american-option-dynamic-chebyshev.md)
for the full baseline comparison against QLNet, Longstaff-Schwartz regression,
and LSPI.

Run it with:

```bash
dotnet run --project examples/AmericanOptionDynamicChebyshev/AmericanOptionDynamicChebyshev.csproj
```

## Validation Checklist

For any continuous-state Bellman model:

1. Validate value and policy away from Chebyshev construction nodes.
2. Check monotonicity or concavity when the economics imply it.
3. Confirm policy switches are stable under node-count changes.
4. Compare against a known solution, quant-library oracle, or independent
   discretization when available.
5. Inspect derivatives only on smooth active branches; derivative jumps can
   occur where the optimal action changes.
6. Look at `ClampedLookups`. If it is not 0, widen the state range and confirm the
   answers don't change. See [Choose the state range](#choose-the-state-range).

## Current Limits

This first API is intentionally small. It does not yet support:

- multi-dimensional state;
- continuous-action optimization;
- infinite-horizon fixed-point iteration;
- explicit residual-curve reporting;
- adaptive state-domain expansion;
- vector-valued rewards or constraints.

Those are natural future extensions, but the current API already gives a
general pattern for finite-horizon continuous-state problems with a discrete
action grid.

## Sources

1. QuantEcon. [`ContinuousDPs.jl`](https://github.com/QuantEcon/ContinuousDPs.jl).
2. Miranda, M. J. and Fackler, P. L. (2002). *Applied Computational Economics and Finance*. MIT Press.
3. Perla, J., Sargent, T. J., and Stachurski, J. ["Optimal Growth I: The Stochastic Optimal Growth Model."](https://julia.quantecon.org/dynamic_programming/optgrowth.html)

[Citations](citations.md) lists more, including portfolio libraries.
