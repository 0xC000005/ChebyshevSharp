---
title: American Option Dynamic Chebyshev Case Study
---

# American Option Dynamic Chebyshev Case Study

This example prices an American put with Chebyshev interpolation inside a backward
recursion. It compares the result with QLNet's finite-difference engine and with two
simulation methods. The code is in `examples/AmericanOptionDynamicChebyshev`:

```bash
dotnet run -c Release --project examples/AmericanOptionDynamicChebyshev/AmericanOptionDynamicChebyshev.csproj
```

The idea is to keep the exercise decision exact and interpolate only the value of waiting:

```text
has a kink:  option value = max(payoff, value of waiting)
smooth:      value of waiting
```

For the theory, see [From MDPs to Chebyshev Collocation](from-mdps-to-chebyshev-collocation.md).
For a reusable recipe, see
[Continuous-State Dynamic Programming](continuous-state-dynamic-programming.md).

## The Contract

| Input | Value |
| --- | ---: |
| Right | put |
| Strike | `100` |
| Risk-free rate | `5%` |
| Dividend yield | `0%` |
| Volatility | `20%` |
| Life | `2026-05-15` to `2027-05-15` |
| Exercise dates | today, then every five days (73 dates) |

Every method on this page prices this contract. The number of dates is set once, in
`AmericanOptionRequest.ExerciseSteps`, and all four pricers read it there. A computer model of an American option
always works with a finite set of exercise dates, and the number of dates changes the
price. With daily exercise the same put is worth `6.0887` at spot 100 instead of `6.0823`.
Comparing models with different dates would mix that gap into the error.

## Results

At spot 100:

| Method | Price | Error | Time |
| --- | ---: | ---: | --- |
| QLNet finite differences | `6.0823` | reference | 0.5 s per spot |
| Dynamic Chebyshev | `6.0823` | below `0.0001` | 0.35 s to build, then 14 µs per spot |
| Longstaff-Schwartz | `6.1415` | `0.0592` (standard error `0.0660`) | 45 ms per price |
| LSPI | `5.9002` | `-0.1821` (standard error `0.0767`) | 1 s per price |

The European put is worth `5.5735`. Times are single local runs on an Intel Core
i7-12700K and will differ on other machines. QLNet and Dynamic Chebyshev return price,
Delta and Gamma in the time shown; the simulation methods return only a price.

The QLNet time covers three solves, because Gamma is a difference of three values; a price
alone needs one. Its grid has 1,460 time steps and 1,600 spot points. A grid half that size
in each direction takes about a third of the time and moves this price by less than
`0.0001`. So the build pays off when many spots are needed. For a few spots, the QLNet solve is just
as good.

## The Recursion

On exercise date $t_i$ the holder compares the payoff $h(S)=\max(K-S,0)$ with the value
of waiting:

$$
\begin{aligned}
C_i(S)&=e^{-r\Delta t}\,\mathbb{E}\!\left[V_{i+1}(S_{i+1})\mid S_i=S\right],\\
V_i(S)&=\max\left(h(S),C_i(S)\right),\\
V_N(S)&=h(S).
\end{aligned}
$$

Under Black-Scholes the next spot is known up to one normal variable $Z$:

$$
\begin{aligned}
S_{i+1}&=S\,e^{m+\sigma\sqrt{\Delta t}\,Z},\\
m&=(r-q-\tfrac12\sigma^2)\Delta t.
\end{aligned}
$$

So $C_i$ is an ordinary integral that can be computed directly, with no simulated paths.

Working backward from maturity, each step does three things:

1. Compute $C_i$ at the Chebyshev nodes by integrating $V_{i+1}$.
2. Interpolate $C_i$ through those nodes.
3. Find the spot where $C_i(S)=h(S)$. This is the exercise boundary, and the next
   integral needs it.

`Evaluate` uses the interpolant from the first date. It returns the price, Delta and Gamma
of waiting, or those of the payoff where exercising is worth more.

```csharp
var model = new DynamicChebyshevAmericanOptionPricer().Build(
    request,
    new DynamicChebyshevSettings());   // 201 nodes on [40, 250]

var valueAndGreeks = model.Evaluate(100.0);
double? boundary = model.ExerciseBoundary;
```

The name follows Glau, Mahlstedt and Pötz [1]. Their method computes the expectations
of the Chebyshev polynomials once and reuses them. This example computes a new integral
at each step.

## Split the Integral at the Boundary

$V_{i+1}$ is smooth on each side of the exercise boundary but has a kink on it. With a fixed
set of exercise dates, the slope jumps there: today it goes from `-1` to about `-0.95`. At
maturity the kink is at the strike and the slope jumps by 1.

A quadrature rule laid across that kink makes a small error that depends on where the
quadrature points fall. The error changes from node to node, so the interpolant picks up
small ripples. They barely affect the price, but two derivatives magnify them.

The example therefore splits the integral at the boundary and applies a 32-point
Gauss-Legendre rule to each side. The results then settle as nodes are added:

| Nodes | Boundary | Price at 82 | Gamma at 82 | Price at 100 | Gamma at 100 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `41` | `81.9334` | `18.00344` | `0.02487` | `6.09563` | `0.02386` |
| `81` | `81.9501` | `18.00256` | `0.02656` | `6.08267` | `0.02313` |
| `121` | `81.9708` | `18.00150` | `0.02754` | `6.08233` | `0.02298` |
| `161` | `81.9715` | `18.00146` | `0.02761` | `6.08230` | `0.02298` |
| `201` | `81.9715` | `18.00146` | `0.02761` | `6.08230` | `0.02298` |

An earlier version of this example used one 8-point Gauss-Hermite rule across the kink.
On `[5, 250]`, its Gamma at spot 82 was `0.0257` with 81 nodes and `0.0186` with 321.
More nodes made it worse.

**Split the integral, not the interpolant.** The value of waiting is an average over the
next step, so it is smooth through today's boundary and needs no knot there. Putting a
`ChebyshevSpline` knot at the boundary was tried in that earlier version, and it made the
nearby Gamma worse.

## Continue the Curve Past the Edge

The interpolant covers spots from 40 to 250, but the next spot can land outside. Far from the
strike the value of waiting is close to a straight line, so the example extends it there
along its slope at the edge. A put never gains when the spot rises and a call never loses, so a
slope with the wrong sign is set to zero. Without that, small errors in a slope close to zero
grow at every step: with daily exercise the put at spot 250 came out at `0.24` instead of
`0.00002`.

An earlier version, with 161 nodes, held it constant instead. For a call that made exercising look better than
waiting near the top of the range, and the error spread inward. A call without dividends shows
it, because exercising early never pays and the exact price is the European one:

| Spot | European call | Dynamic Chebyshev | Held constant |
| ---: | ---: | ---: | ---: |
| `40` | `0.00002` | `0.00002` | `0.00221` |
| `100` | `10.45058` | `10.45058` | `10.45086` |
| `200` | `104.87772` | `104.87773` | `104.31899` |
| `250` | `154.87706` | `154.87706` | `150.62469` |

The tests compare this call with the Black-Scholes formula at every 2.5 from 40 to 250. Price
and Delta are within `0.00002` and Gamma is within `0.0001`. The largest Gamma errors are at the
two ends of the range, where Gamma itself is below `0.00001`, and more nodes do not reliably
reduce them. Half a unit inside, the error for this call is about `0.000001`. A put with a zero interest rate
passes the same test.

**The straight line is an approximation, so choose a range wider than the spots you need.** It is poor
when the curve still bends at the edge. Compared with a model on `[10, 1000]`, the largest price
errors are:

| Contract | Spots 40 to 250 | Spots 50 to 200 | Spots 60 to 180 |
| --- | ---: | ---: | ---: |
| Call, no dividends | `0.000003` | `0.000001` | `0.0000004` |
| Call, 2% dividends | `0.044` | `0.0032` | `0.0006` |
| Call, no dividends, 40% volatility | `0.12` | `0.019` | `0.0070` |

With 2% dividends the exercise boundary is at 278, just outside the range. Gamma at exactly
250 is then wrong by `0.12`, and more nodes do not fix it. At 249.5 the error is `0.0005`.

**More exercise dates need more nodes**, because the error at the edge builds up at every step.
With daily exercise and 201 nodes, the call without dividends is too low by `0.016` at spot 200
and by `0.061` at 250. With 401 nodes both errors are below `0.0001`, and the build takes about
3.5 s.

## The Exercise Boundary

<figure>

![Payoff and value of waiting for spots 70 to 110. They cross at spot 81.97: exercise below it, wait above it.](../images/american-boundary-light.svg)
![Payoff and value of waiting for spots 70 to 110. They cross at spot 81.97: exercise below it, wait above it.](../images/american-boundary-dark.svg)

<figcaption>Figure 1. The put today. Exercise where the payoff is above the value of waiting. The value of waiting is smooth; the larger of the two bends at the boundary.</figcaption>
</figure>

| Spot | Payoff | Value of waiting | Difference | Decision |
| ---: | ---: | ---: | ---: | --- |
| `70` | `30.0000` | `29.9315` | `-0.0685` | exercise |
| `75` | `25.0000` | `24.9315` | `-0.0685` | exercise |
| `80` | `20.0000` | `19.9429` | `-0.0571` | exercise |
| `82` | `18.0000` | `18.0015` | `0.0015` | wait |
| `86` | `14.0000` | `14.4696` | `0.4696` | wait |
| `90` | `10.0000` | `11.4802` | `1.4802` | wait |
| `100` | `0.0000` | `6.0823` | `6.0823` | wait |

The two values cross at spot `81.97`. At 82 they differ by less than a cent, so a small
pricing error there is enough to change the decision.

The table and the node comparison come from `-- --boundary-diagnostics`.

## Accuracy Across Spots

`-- --case-assessment` compares all three methods with QLNet at ten spots. It also prints the
call check above.

| Spot | QLNet price | Chebyshev price | QLNet Delta | Chebyshev Delta | QLNet Gamma | Chebyshev Gamma |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `82` | `18.0015` | `18.0015` | `-0.9480` | `-0.9483` | `0.0276` | `0.0276` |
| `86` | `14.4696` | `14.4696` | `-0.8140` | `-0.8140` | `0.0343` | `0.0343` |
| `90` | `11.4802` | `11.4802` | `-0.6828` | `-0.6828` | `0.0313` | `0.0313` |
| `94` | `8.9909` | `8.9909` | `-0.5640` | `-0.5640` | `0.0281` | `0.0281` |
| `98` | `6.9507` | `6.9507` | `-0.4583` | `-0.4583` | `0.0247` | `0.0247` |
| `102` | `5.3058` | `5.3058` | `-0.3664` | `-0.3664` | `0.0212` | `0.0212` |
| `106` | `4.0008` | `4.0009` | `-0.2883` | `-0.2883` | `0.0179` | `0.0179` |
| `110` | `2.9818` | `2.9819` | `-0.2233` | `-0.2233` | `0.0147` | `0.0147` |
| `114` | `2.1980` | `2.1980` | `-0.1705` | `-0.1705` | `0.0118` | `0.0118` |
| `118` | `1.6036` | `1.6036` | `-0.1284` | `-0.1284` | `0.0093` | `0.0093` |

The only visible gap is the Delta at 82, next to the exercise boundary. A separate
calculation integrates the Black-Scholes transition exactly on a fine log-spot grid. It gives
`-0.94832`, which is the Chebyshev value. The tests check both the model and QLNet against
that calculation at spots 82, 86 and 100.

QLNet's built-in Gamma is unreliable at 82: it moves between `0.021` and `0.050` as the grid
is refined. The example instead takes a second difference of QLNet's value of waiting.

## The Simulation Methods

Both use 12,000 paths and estimate the value of waiting from simulated prices.

- **Longstaff-Schwartz** [2] regresses later cashflows on $1$, $S/K$ and $(S/K)^2$, using only
  paths that are in the money. The result is never allowed below today's payoff, because
  the holder can exercise immediately.
- **LSPI** (least-squares policy iteration) [3] is a reinforcement-learning method. It fits
  one set of seven weights for all dates and improves the exercise rule until it stops
  changing. The rule exercises only when the payoff is positive and above the fitted
  value. It then prices that rule on new paths.

| Spot | QLNet price | Longstaff-Schwartz | LSPI | QLNet Gamma | Longstaff-Schwartz Gamma | LSPI Gamma |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `82` | `18.0015` | `18.0000` | `17.8587` | `0.0276` | `0.0388` | `0.1166` |
| `90` | `11.4802` | `11.4595` | `11.1739` | `0.0313` | `0.1606` | `-0.1340` |
| `98` | `6.9507` | `6.9964` | `6.6963` | `0.0247` | `0.0370` | `0.0189` |
| `106` | `4.0008` | `4.0205` | `3.9839` | `0.0179` | `-0.0422` | `-0.0382` |
| `114` | `2.1980` | `2.1729` | `2.2273` | `0.0118` | `-0.0585` | `0.0527` |

Longstaff-Schwartz prices are close. Over all ten spots, LSPI prices are up
to about 6% too low, the worst at spot 94. A likely reason is that one small set of weights has to cover every date. At
82 its price is even below today's payoff of 18, so the learned rule gives up value by waiting.

Neither gives a usable Gamma this way. It is a second difference of noisy prices with a
bump of `0.5`, which divides the noise by `0.25`. Practical Monte Carlo Greeks need
dedicated estimators, which this example does not include.

### Check against published values

`-- --thesis-benchmark` runs Longstaff-Schwartz on the two-asset max-call from Table 2.1 of
the Kan thesis [4]: strike 100, rate 5%, dividend yield 10%, volatility 20%, three years, nine
exercise dates and 200,000 paths.

| Initial spot | Thesis | Thesis standard error | This example | Difference |
| ---: | ---: | ---: | ---: | ---: |
| `90` | `8.063` | `0.010` | `8.066` | `0.003` |
| `100` | `13.861` | `0.012` | `13.860` | `-0.001` |
| `110` | `21.333` | `0.014` | `21.276` | `-0.057` |

The first two agree. The third is 0.3% low, about four of the thesis's standard errors.

## When to Use Which

- **Dynamic Chebyshev** needs a known model and few state variables. It is worth building
  when you need prices and Greeks at many spots.
- **Finite differences** need the same conditions and are simplest for a few prices.
- **Simulation** handles many assets and path-dependent payoffs, where grids become too
  large.
- **Reinforcement learning** is for problems where the model is unknown. Here it is known,
  so learning it from samples only adds error.

These results cover one put with one underlying and constant volatility. They don't show
how the method behaves for other products.

## Sources

1. Glau, K., Mahlstedt, M., and Pötz, C. (2019). ["A New Approach for American Option Pricing: The Dynamic Chebyshev Method."](https://doi.org/10.1137/18M1193001)
2. Longstaff, F. A. and Schwartz, E. S. (2001). ["Valuing American Options by Simulation: A Simple Least-Squares Approach."](https://doi.org/10.1093/rfs/14.1.113)
3. Lagoudakis, M. G. and Parr, R. (2003). ["Least-Squares Policy Iteration."](https://jmlr.org/papers/v4/lagoudakis03a.html)
4. Kan, K. H. (2010). [*Simulation-based Valuation and Counterparty Exposure Estimation of American Options*](https://ir.lib.uwo.ca/etd/52/). PhD thesis.

[Citations](citations.md) lists more, including the QLNet source files.
