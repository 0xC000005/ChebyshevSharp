---
title: Fixed-Rate Bond Case Study
---

# Fixed-Rate Bond Case Study

Should you replace a fixed-rate bond pricer with a Chebyshev model? **No.** The price is a
short sum of discounted payments. Evaluating that sum directly is exact, and faster than any
fit tried here. This page shows the comparison, because the same check is worth doing before
you build any surrogate. It also shows which input breaks a fit of the whole pricer, and why.

The code is in `examples/FixedRateBondSurrogate`:

```bash
dotnet run -c Release --project examples/FixedRateBondSurrogate/FixedRateBondSurrogate.csproj -- --compare
```

## The Bond

| Input | Value |
| --- | --- |
| Bond | fixed rate, semiannual coupons, 30/360, repaid at 100 |
| Calendar | U.S. government bond, payments moved to the next business day within the month |
| Curve | Federal Reserve fitted nominal curve of 2026-05-15, 60 semiannual zero rates, linear in between |
| Reference | QLNet `FixedRateBond` with `DiscountingBondEngine` |

A pricing request has 62 inputs: a bump in basis points for each of the 60 zero rates, then
coupon and maturity. The output is the price per 100 of face value, including accrued
interest.

Curve risk is the *DV01 ladder*: the price change per basis point for each of the 60 rates.
From central one-basis-point bumps, one ladder needs 120 prices.

Running the example without `--compare` prices a 30-year 4.5% bond. QLNet gives `89.2642`.

## Use the Formula

Each payment $k$ is a principal amount $R_k$ plus the coupon rate $c$ times a fixed amount $M_k$:

$$
Q=\sum_k\left(R_k+c\,M_k\right)e^{-t_k z(t_k)},
$$

where $z(t_k)$ is the zero rate at the payment time. It lies on a straight line between two
neighbouring curve rates, so the derivative with respect to each rate is exact and cheap:

$$
\frac{\partial Q}{\partial z_j}=-\sum_k\left(R_k+c\,M_k\right)t_k\,w_{jk}\,e^{-t_k z(t_k)},
$$

with $w_{jk}$ the weight of rate $j$ at time $t_k$. One pass over the payments gives the price, all
60 rate sensitivities and the coupon sensitivities.

`CashflowBondPricer` does this. QLNet builds the payment schedule once for each maturity date,
and the schedule is then reused.

An earlier version of this example recommended interpolating each discount factor with
Chebyshev polynomials. That only approximated an exponential that can be computed directly.

## Results

Worst error against QLNet over nine bonds with different curves, coupons and maturities. The
DV01 error is the sum of absolute errors divided by the sum of absolute reference values.

| Method | Price error | DV01 error | Prices to build | One ladder |
| --- | ---: | ---: | ---: | ---: |
| QLNet, 120 prices | 0 | 0% | none | 5 ms |
| Cashflow formula, 120 prices | `1E-13` | 0.00% | none | 0.07 ms |
| Cashflow formula, exact derivatives | `1E-13` | 0.00% | none | 0.0007 ms |
| Tensor train, 5 maturity nodes | `2.2` | 286% | 126,292 | 1.3 ms |
| Tensor train, 21 maturity nodes | `14` | 713% | 131,671 | 1.5 ms |

The two fits take all 62 inputs, with five nodes for each rate and the coupon. Here is the same fit
without maturity as an input, for 30-year bonds with the same curves and coupons:

| Method | Price error | DV01 error | Prices to build | One ladder |
| --- | ---: | ---: | ---: | ---: |
| Cashflow formula, exact derivatives | `1E-13` | 0.00% | none | 0.0007 ms |
| Tensor train | `0.0002` | 0.01% | 3,444 | 0.25 ms |

This fit is accurate, so the 60 rates and the coupon are not the problem. But it is less accurate
than the formula and hundreds of times slower for a ladder. Repricing with the formula 120 times is
faster too.

The fits use their own derivatives. Times are for one thread of an Intel Core i7-12700K, with
.NET's profile-guided recompilation turned off so that they are repeatable. With it on, QLNet and
the formula's 120 prices take a little over half as long.

## Why Maturity Breaks the Fit

Maturity is the only input that separates the two tables, and giving it more nodes made the fit
worse. There are two reasons.

**Each rate matters only near one maturity.** The principal is paid at maturity, so the
sensitivity to the 10-year rate looks like this for a 4.5% bond:

| Maturity in years | 9.5 | 10 | 10.5 | 11 | 30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Price change per basis point of the 10-year rate | 0 | `-0.0636` | `-0.0021` | `-0.0014` | `-0.0014` |

All 60 rates have such a spike, each at a different maturity. One smooth polynomial in
maturity cannot follow them.

**The price jumps as maturity moves by a day.** Payment dates are counted back from maturity,
so moving maturity by one day moves every coupon date. Weekends, holidays and the 30/360 rule
then change the payments in steps:

| Maturity | Last payment | Price |
| --- | --- | ---: |
| 2039-11-10 | 2039-11-10 | `96.2438` |
| 2039-11-11, a holiday | 2039-11-14 | `96.2365` |
| 2039-11-12 | 2039-11-14 | `96.2366` |
| 2055-02-28 | 2055-02-26 | `89.2708` |
| 2055-03-01 | 2055-03-01 | `89.4782` |

The last step, at the end of February, moves the price by `0.21` in one day.

The formula avoids both problems because it takes the schedule from the calendar instead of
learning it.

## When a Fit Is Worth Trying

- **You have no cheap formula.** A [callable bond](callable-bond-surrogate.md) needs a tree or a
  backward recursion for every price. There, Chebyshev interpolation *inside* the recursion
  works well.
- **The inputs act smoothly.** Keep dates and schedules outside the fit, and build one model per
  schedule.
- **It beats the best direct method, not just the slowest one.** Compared only with QLNet, the
  accurate fit looks more than ten times faster. The formula is faster still, and exact.

## Check It

```bash
dotnet test tests/ChebyshevSharp.Tests/ChebyshevSharp.Tests.csproj --filter "FullyQualifiedName~CashflowBond|FullyQualifiedName~FixedRateBond"
```

The tests compare the formula's prices and rate sensitivities with QLNet for all nine bonds, and
check the one-day jump. They do not rerun the fits.

Sources are in [Citations](citations.md).
