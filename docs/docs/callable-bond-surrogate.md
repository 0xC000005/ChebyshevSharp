---
title: Callable Bond Case Study
---

# Callable Bond Case Study

The issuer of a callable bond can repay it early at a fixed price. This example prices such
a bond, and its sensitivity to 60 points on the yield curve, in four ways: a copy of QLNet's
tree, two Chebyshev fits of the finished price, and Chebyshev interpolation inside the
backward recursion. The code is in `examples/CallableBondSurrogate`:

```bash
dotnet run -c Release --project examples/CallableBondSurrogate/CallableBondSurrogate.csproj -- --compare
```

Two results stand out:

- Fitting the finished price fails. Interpolating the value of *not* calling, one date at a
  time, agrees with a 1,600-step tree to
  `0.005` in price.
- The 80-step tree that is usually treated as the truth is itself up to `0.20` off in price
  and 15% off in curve risk. A model can look wrong only because the tree is coarse.

## The Bond

| Input | Value |
| --- | --- |
| Bond | fixed rate, semiannual coupons, 30/360, repaid at 100 |
| Call | on every coupon date from the first call date, at a fixed price |
| Rate model | one-factor Hull-White, mean reversion 3% |
| Curve | Federal Reserve fitted nominal curve of 2026-05-15, 60 semiannual zero rates, linear in between |
| Reference | QLNet `TreeCallableFixedRateBondEngine`, 80 steps |

A pricing request has 65 inputs: a bump in basis points for each of the 60 zero rates, then
coupon, maturity, first call date, call price and volatility. The output is the price per
100 of face value, including accrued interest.

Curve risk is the *DV01 ladder*: the price change per basis point for each of the 60 rates,
from central one-basis-point bumps. One ladder needs 120 prices.

Running the example without `--compare` prices a 30-year 6% bond, first callable after five
years at 100, with 1% volatility. QLNet gives `100.3128`. The same bond without the call is
worth `112.2944`, so the issuer's option is worth `11.9816`.

The example covers this one bond family. It has no stub periods, settlement lag,
amortization or calls between coupon dates.

## Results

Worst error over seven bonds with different curves, maturities and volatilities. The DV01
error is the sum of absolute errors divided by the sum of absolute reference values.

| Method | Price error against the 80-step tree | DV01 error against the 80-step tree | Price error against the model | DV01 error against the model | One ladder |
| --- | ---: | ---: | ---: | ---: | ---: |
| QLNet tree, 80 steps | 0 | 0% | `0.20` | 15.1% | 38 ms |
| Tree copy, 80 steps | 0 | 0% | `0.20` | 15.1% | 1.7 ms |
| Tensor train on all 65 inputs | `10` | 126% | `10` | 123% | 0.6 ms |
| Tensor train on 3 curve factors | `2.2` | 108% | `2.2` | 107% | 0.3 ms |
| Dynamic Chebyshev, 41 nodes | `0.24` | 15.0% | `0.045` | 2.7% | 230 ms |
| Dynamic Chebyshev, 81 nodes | `0.20` | 15.3% | `0.0001` | 0.02% | 800 ms |
| Tree copy, 400 steps | `0.17` | 12.5% | `0.026` | 6.7% | 75 ms |
| Tree copy, 1,600 steps | `0.19` | 15.0% | `0.005` | 3.7% | 2,000 ms |

"The model" is a refined Hull-White value: Dynamic Chebyshev with 161 nodes, twice the
quadrature points and a wider range of rates. It uses the same method as two of the rows, so it
is not an independent reference. The trees are a separate check: their price error against it
falls as steps are added.

Times are medians of five local runs on an Intel Core i7-12700K with 20 threads. Every method
runs its bumps in parallel except QLNet, which runs them one after another. The two fits leave
out their build time.

## Why Fitting the Finished Price Fails

Three nodes for each of 65 inputs would need $3^{65}\approx 10^{31}$ prices, so a full grid
is impossible. A tensor train needs only about 10,000 prices, but it assumes the
inputs interact in a simple way. Here they do not: which curve points matter depends on when
the issuer is likely to call, and that depends on every other input.

The second fit replaces the 60 rates with level, slope and curvature, leaving 8 inputs. It is
better, but it cannot react correctly to a bump in a single rate. The bump is spread over
the whole curve before the fit sees it. Even on curves made only of level, slope and curvature,
its price is up to `1.0` off.

Both fits also smooth over the kink that the call decision puts in the price.

## Interpolate the Value of Not Calling

On a call date the issuer pays the smaller of the call price $K$ and the value $C_i(x)$ of
leaving the bond outstanding. With $c_i$ the coupon on that date,

$$
V_i(x)=c_i+\min\left(K,\;C_i(x)\right).
$$

$V_i$ has a kink where the issuer starts to call. $C_i$ has none, because it is an average
over the next date's rates. So the example interpolates $C_i$ and applies the `min` exactly.
The state $x$ is the random part of the short rate $r(t)=x(t)+\varphi(t)$.

Working backward from maturity, each date takes three steps:

1. Compute $C_i$ at the Chebyshev nodes by integrating $V_{i+1}$.
2. Interpolate $C_i$ through those nodes.
3. Find the rate below which the issuer calls. The next integral is split there. Below it the
   value is the constant $c_{i+1}+K$, and above it a 32-point Gauss-Legendre rule handles a
   smooth function.

Nothing is decided before the first call date, so a single step from today reaches it.

This is the same method as the [American option example](american-option-dynamic-chebyshev.md).
Glau and others applied it to callable bonds; see [Citations](citations.md).

### Step with discount factors, not forward rates

The Hull-White model has an exact formula for each step:

$$
C_i(x)=P(t_i,t_{i+1};x)\;\mathbb{E}\left[V_{i+1}(x_{i+1})\mid x_i=x\right],
$$

where $x_{i+1}$ is normal under the measure that goes with the discount factor $P$. The curve
enters only through the ratio $P(0,t_{i+1})/P(0,t_i)$.

An earlier version of this example used the instantaneous forward rate instead. With linear
zero rates, that forward jumps at every curve point, and the coupon dates sit right
beside those points. The price was wrong by up to `2.8` even for a bond that is never called.

That suggests a useful test for any callable pricer: set the call price so high that nobody
would pay it, and check that the result is the price of the plain bond. Widen the range of
rates for this check. Without the call, the value grows exponentially as rates fall, and the
default range of six standard deviations leaves the high-volatility bond `1.0` off. With
eight, all seven bonds are within `0.003`. With the call in place, the same change moves no price
by more than `0.002`.

### How many nodes

For the 30-year bond above:

| Method | Price | DV01 error |
| --- | ---: | ---: |
| Dynamic Chebyshev, 21 nodes | `100.0746` | 15.6% |
| Dynamic Chebyshev, 41 nodes | `100.3913` | 2.7% |
| Dynamic Chebyshev, 81 nodes | `100.3936` | 0.02% |
| Tree, 80 steps | `100.3128` | 12.6% |
| Tree, 400 steps | `100.3804` | 4.8% |
| Tree, 1,600 steps | `100.3905` | 2.6% |

## Why the Tree's Curve Risk Is Off

A tree knows the rate only at a limited number of points per date, and at each point the bond
is either called or not. So the tree gets the chance of a call on each date only roughly. That
chance decides how the curve risk is shared between that date and later ones.

The call is the only cause. With the call removed, the 80-step tree matches the plain bond's
price and ladder to rounding. A different bump size does not help: for the 30-year bond the
error is 15% with a bump of 0.1 basis points, 13% with 1 and 11% with 10.

The total over all 60 rates is much better than the individual entries: it is within about 3%
for all seven bonds.

## Which One to Use

| You need | Use |
| --- | --- |
| The same numbers as QLNet's 80-step engine | the tree copy |
| The value and curve risk of the Hull-White model itself | Dynamic Chebyshev with 81 nodes |

The tree copy, `CallableTreePricer`, gives QLNet's prices to rounding. It is faster because it
builds the tree once per bond and because its bumps can run in parallel. It uses no
interpolation at all.

Before you score a fast model against a pricing engine, check how far that engine is from
its own limit. Here the best model and the worst tree disagree by 15%, and the tree is the
one that is wrong.

## Check It

```bash
dotnet test tests/ChebyshevSharp.Tests/ChebyshevSharp.Tests.csproj --filter "FullyQualifiedName~CallableBond"
```

The tests compare the tree copy with QLNet, Dynamic Chebyshev with a 1,600-step tree and with
plain bonds, and check the main conclusions of this page on the 30-year bond.

Sources are in [Citations](citations.md).
