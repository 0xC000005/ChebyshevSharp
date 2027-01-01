using ChebyshevSharp;
using FixedRateBondSurrogate;
using MathNet.Numerics.Distributions;
using MathNet.Numerics.Integration;
using MathNet.Numerics.RootFinding;

namespace CallableBondSurrogate;

/// <summary>
/// Prices the callable bond by backward recursion over its call dates, with one 1-D Chebyshev
/// interpolant of the continuation value per date. The state is x in r(t) = x(t) + phi(t),
/// dx = -a x dt + sigma dW, x(0) = 0. Every step uses the exact Hull-White transition, so the
/// curve enters only through discount factors and no instantaneous forward rate is needed.
/// </summary>
public sealed class DynamicChebyshevCallablePricer
{
    // The normal density beyond eight standard deviations is below 1e-14.
    private const double TailWidth = 8.0;

    private readonly CallableBondFullDimensionalWrapper _wrapper;
    private readonly IFixedRateBondReferencePricer _straightPricer = new QlNetFixedRateBondReferencePricer();
    private readonly int _stateNodes;
    private readonly double _stateWidth;
    private readonly GaussLegendreRule _rule;

    /// <param name="stateWidth">Half-width of the state domain, in standard deviations of x at maturity.</param>
    public DynamicChebyshevCallablePricer(
        CallableBondFullDimensionalWrapper wrapper,
        int stateNodes = 81,
        int quadratureOrder = 32,
        double stateWidth = 6.0)
    {
        _wrapper = wrapper;
        _stateNodes = stateNodes;
        _stateWidth = stateWidth;
        _rule = new GaussLegendreRule(-1.0, 1.0, quadratureOrder);
    }

    public double Price(double[] fullPoint)
    {
        CallableBondRequest request = _wrapper.ToRequest(fullPoint);
        Event[] events = BuildEvents(request);
        int firstCall = Array.FindIndex(events, item => item.IsCallable);

        double a = request.HullWhiteMeanReversion;
        double sigma = request.HullWhiteSigma;
        double halfWidth = _stateWidth * sigma * Math.Sqrt(Decay(2.0 * a, events[^1].Time));

        // At maturity the holder receives the last cashflow whatever the rate is.
        Func<double, double> continuation = _ => 0.0;
        double kink = double.NegativeInfinity;

        for (int i = events.Length - 2; i >= firstCall; i--)
        {
            Event current = events[i];
            Event next = events[i + 1];
            Func<double, double> nextContinuation = continuation;
            double nextKink = kink;

            var approximation = new ChebyshevApproximation(
                (point, _) => Continuation(request, current, next, point[0], nextContinuation, nextKink),
                numDimensions: 1,
                domain: [[-halfWidth, halfWidth]],
                nNodes: [_stateNodes]);
            approximation.Build(verbose: false);

            continuation = x => approximation.VectorizedEval([Math.Clamp(x, -halfWidth, halfWidth)], [0]);
            kink = current.IsCallable
                ? CallBoundary(continuation, request.CallPrice, halfWidth)
                : double.NegativeInfinity;
        }

        // Nothing is decided before the first call date, so one step from today reaches it.
        double value = events.Take(firstCall).Sum(item => item.Cashflow * item.Discount);
        return value + Continuation(request, new Event(0.0, 1.0, 0.0, false), events[firstCall], 0.0, continuation, kink);
    }

    /// <summary>
    /// P(s, t; x) times the expected value at t under the t-forward measure, in which x(t) is normal.
    /// Below the kink the issuer calls and the value is constant; only the other side needs quadrature.
    /// </summary>
    private double Continuation(
        CallableBondRequest request,
        Event from,
        Event to,
        double x,
        Func<double, double> nextContinuation,
        double nextKink)
    {
        double a = request.HullWhiteMeanReversion;
        double sigma = request.HullWhiteSigma;
        double dt = to.Time - from.Time;
        double b = Decay(a, dt);
        double mean = x * Math.Exp(-a * dt) - 0.5 * sigma * sigma * b * b;
        double deviation = sigma * Math.Sqrt(Decay(2.0 * a, dt));
        double bond = to.Discount / from.Discount * Math.Exp(
            -b * x + 0.5 * (IntegralVariance(a, sigma, dt) + IntegralVariance(a, sigma, from.Time) - IntegralVariance(a, sigma, to.Time)));

        double split = Math.Clamp((nextKink - mean) / deviation, -TailWidth, TailWidth);
        double half = 0.5 * (TailWidth - split);
        double expected = double.IsNegativeInfinity(nextKink) ? 0.0 : request.CallPrice * Normal.CDF(0.0, 1.0, split);
        for (int i = 0; i < _rule.Order; i++)
        {
            double z = split + half * (1.0 + _rule.GetAbscissa(i));
            expected += half * _rule.GetWeight(i) * Normal.PDF(0.0, 1.0, z) * nextContinuation(mean + deviation * z);
        }

        return bond * (to.Cashflow + expected);
    }

    /// <summary>Variance of the integral of x from 0 to t.</summary>
    private static double IntegralVariance(double a, double sigma, double t)
        => sigma * sigma / (a * a) * (t - 2.0 * Decay(a, t) + Decay(2.0 * a, t));

    /// <summary>The integral of exp(-rate * s) for s from 0 to t.</summary>
    private static double Decay(double rate, double t) => (1.0 - Math.Exp(-rate * t)) / rate;

    /// <summary>The rate state below which the issuer calls. The continuation value falls as rates rise.</summary>
    private static double CallBoundary(Func<double, double> continuation, double callPrice, double halfWidth)
    {
        double Gap(double x) => continuation(x) - callPrice;
        return Gap(-halfWidth) <= 0.0 ? double.NegativeInfinity
            : Gap(halfWidth) >= 0.0 ? double.PositiveInfinity
            : Brent.FindRoot(Gap, -halfWidth, halfWidth, accuracy: 1e-12, maxIterations: 200);
    }

    private Event[] BuildEvents(CallableBondRequest request)
    {
        FixedRateBondResult straight = _straightPricer.Price(new FixedRateBondRequest(
            request.ValuationDate,
            request.EffectiveDate,
            request.MaturityDate,
            request.Coupon,
            request.Notional,
            request.ZeroCurve,
            request.SettlementDays));
        DateTime maturity = straight.Cashflows.Max(cashflow => cashflow.PaymentDate.Date);

        // The supported bonds are callable on every coupon date from the first call date onwards.
        return straight.Cashflows
            .Where(cashflow => !cashflow.HasOccurred)
            .GroupBy(cashflow => cashflow.PaymentDate.Date)
            .OrderBy(group => group.Key)
            .Select(group =>
            {
                double time = (group.Key - request.ValuationDate.Date).TotalDays / 365.0;
                return new Event(
                    time,
                    CallableTreePricer.DiscountFactor(request, time),
                    group.Sum(cashflow => cashflow.Amount),
                    group.Key >= request.FirstCallDate.Date && group.Key < maturity);
            })
            .ToArray();
    }

    private sealed record Event(double Time, double Discount, double Cashflow, bool IsCallable);
}
