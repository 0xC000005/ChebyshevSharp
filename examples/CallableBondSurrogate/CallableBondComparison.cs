using System.Diagnostics;
using ChebyshevSharp;
using MathNet.Numerics.LinearAlgebra;

namespace CallableBondSurrogate;

/// <summary>One bond and curve: 60 curve bumps in basis points, then coupon, maturity, first call, call price and volatility.</summary>
public sealed record CallableBondPoint(string Name, double[] Coordinates);

/// <summary>Worst errors of one method over the tested bonds, against the 80-step tree and against the converged model.</summary>
public sealed record CallableBondMethodResult(
    string Method,
    double PriceErrorVsTree,
    double LadderErrorVsTree,
    double PriceErrorVsModel,
    double LadderErrorVsModel,
    double LadderMilliseconds);

public static class CallableBondComparison
{
    private const int CurveCount = CallableBondFullDimensionalWrapper.CurveBumpCount;

    private static readonly double[][] ProductDomain =
    [
        [0.03, 0.09],    // coupon
        [12.0, 30.0],    // maturity in years
        [3.0, 8.0],      // first call in years
        [98.0, 104.0],   // call price
        [0.003, 0.025],  // Hull-White volatility
    ];

    // Level, slope and curvature over the 60 curve pillars, one per column.
    private static readonly Matrix<double> CurveFactors = Matrix<double>.Build.Dense(CurveCount, 3, (row, factor) =>
    {
        double x = -1.0 + 2.0 * row / (CurveCount - 1);
        return factor switch { 0 => 1.0, 1 => x, _ => 2.0 * x * x - 1.0 };
    });

    private static readonly Matrix<double> CurveFactorFit = CurveFactors.PseudoInverse();

    public static IReadOnlyList<CallableBondPoint> Points { get; } =
    [
        Point("base 30Y", 0.06, 30.0, 5.0, 100.0, 0.010, _ => 0.0),
        Point("rates up and steeper", 0.08, 20.0, 4.0, 102.0, 0.015, i => FactorCurve([60.0, 20.0, -15.0])[i]),
        Point("rates down and curved", 0.04, 25.0, 7.0, 99.0, 0.006, i => FactorCurve([-50.0, -30.0, 20.0])[i]),
        Point("alternating bumps", 0.08, 20.0, 4.0, 102.0, 0.015, i => i % 2 == 0 ? 90.0 : -90.0),
        Point("wavy bumps", 0.055, 16.0, 3.5, 101.0, 0.020, i => 80.0 * Math.Sin((i + 1) * Math.PI / 10.0)),
        Point("high volatility", 0.06, 30.0, 5.0, 100.0, 0.024, i => FactorCurve([-35.0, 0.0, 15.0])[i]),
        Point("low volatility", 0.05, 18.0, 6.0, 104.0, 0.004, i => 40.0 * Math.Sin((i + 1) * Math.PI / 6.0)),
    ];

    /// <summary>Change in price per basis point for each of the 60 curve pillars, by central differences.</summary>
    public static double[] Dv01Ladder(Func<double[], double> price, double[] point, bool parallel = true)
    {
        var ladder = new double[CurveCount];
        void Bump(int pillar)
        {
            double[] up = (double[])point.Clone();
            double[] down = (double[])point.Clone();
            up[pillar] += 1.0;
            down[pillar] -= 1.0;
            ladder[pillar] = (price(up) - price(down)) / 2.0;
        }

        if (parallel)
        {
            // Fill the pricer's cache once instead of on every thread.
            _ = price(point);
            Parallel.For(0, CurveCount, Bump);
        }
        else
        {
            for (int pillar = 0; pillar < CurveCount; pillar++)
            {
                Bump(pillar);
            }
        }

        return ladder;
    }

    /// <summary>Sum of absolute ladder errors divided by the sum of absolute reference entries.</summary>
    public static double LadderError(double[] actual, double[] expected)
        => actual.Zip(expected, (left, right) => Math.Abs(left - right)).Sum() / expected.Sum(Math.Abs);

    public static IReadOnlyList<CallableBondMethodResult> Run(IReadOnlyList<CallableBondPoint> points, int timingRuns = 5)
    {
        CallableBondFullDimensionalWrapper bond = CallableBondFullDimensionalWrapper.CreateDefault(new QlNetCallableBondReferencePricer());
        Func<double[], double> tree = new CallableTreePricer(bond).Price;
        Func<double[], double> model = new DynamicChebyshevCallablePricer(bond, stateNodes: 161, quadratureOrder: 64, stateWidth: 8.0).Price;

        (string Name, Func<double[], double> Price, bool Parallel)[] methods =
        [
            ("QLNet tree, 80 steps", bond.Price, false),
            ("Tree copy, 80 steps", tree, true),
            ("Global tensor train, 65 inputs", FitAllInputs(tree), true),
            ("Curve-factor tensor train, 8 inputs", FitCurveFactors(tree), true),
            ("Dynamic Chebyshev, 41 nodes", new DynamicChebyshevCallablePricer(bond, stateNodes: 41).Price, true),
            ("Dynamic Chebyshev, 81 nodes", new DynamicChebyshevCallablePricer(bond).Price, true),
            ("Tree copy, 400 steps", new CallableTreePricer(bond, treeTimeStepsOverride: 400).Price, true),
            ("Tree copy, 1,600 steps", new CallableTreePricer(bond, treeTimeStepsOverride: 1_600).Price, true),
        ];

        var treeLadders = points.Select(point => Dv01Ladder(tree, point.Coordinates)).ToArray();
        var modelLadders = points.Select(point => Dv01Ladder(model, point.Coordinates)).ToArray();

        return methods.Select(method =>
        {
            double[][] ladders = points.Select(point => Dv01Ladder(method.Price, point.Coordinates, method.Parallel)).ToArray();
            return new CallableBondMethodResult(
                method.Name,
                points.Max(point => Math.Abs(method.Price(point.Coordinates) - tree(point.Coordinates))),
                ladders.Zip(treeLadders, LadderError).Max(),
                points.Max(point => Math.Abs(method.Price(point.Coordinates) - model(point.Coordinates))),
                ladders.Zip(modelLadders, LadderError).Max(),
                MedianMilliseconds(() => Dv01Ladder(method.Price, points[0].Coordinates, method.Parallel), timingRuns));
        }).ToArray();
    }

    /// <summary>Fits price as a function of all 65 inputs.</summary>
    private static Func<double[], double> FitAllInputs(Func<double[], double> price)
    {
        double[][] domain = [.. Enumerable.Repeat(new[] { -150.0, 150.0 }, CurveCount), .. ProductDomain];
        var surrogate = new ChebyshevTT(
            price,
            numDimensions: domain.Length,
            domain: domain,
            nNodes: Enumerable.Repeat(3, domain.Length).ToArray(),
            maxRank: 4,
            tolerance: 1e-4,
            maxSweeps: 3);
        surrogate.Build(verbose: false, seed: 20260522, method: "cross");
        return surrogate.Eval;
    }

    /// <summary>Replaces the 60 curve bumps with level, slope and curvature, then fits the remaining 8 inputs.</summary>
    private static Func<double[], double> FitCurveFactors(Func<double[], double> price)
    {
        double[][] domain = [.. Enumerable.Repeat(new[] { -100.0, 100.0 }, 3), .. ProductDomain];
        var surrogate = new ChebyshevTT(
            point => price([.. FactorCurve(point[..3]), .. point[3..]]),
            numDimensions: domain.Length,
            domain: domain,
            nNodes: Enumerable.Repeat(5, domain.Length).ToArray(),
            maxRank: 6,
            tolerance: 1e-5,
            maxSweeps: 4);
        surrogate.Build(verbose: false, seed: 20260522, method: "cross");
        return point => surrogate.Eval([.. FitFactors(point[..CurveCount]), .. point[CurveCount..]]);
    }

    /// <summary>The 60 curve bumps made by a level, slope and curvature.</summary>
    public static double[] FactorCurve(double[] factors)
        => (CurveFactors * Vector<double>.Build.Dense(factors)).ToArray();

    /// <summary>Least-squares level, slope and curvature of a bumped curve. The three shapes are not orthogonal.</summary>
    public static double[] FitFactors(double[] curve)
        => (CurveFactorFit * Vector<double>.Build.Dense(curve)).ToArray();

    private static CallableBondPoint Point(
        string name,
        double coupon,
        double maturityYears,
        double firstCallYears,
        double callPrice,
        double sigma,
        Func<int, double> bump)
        => new(name, [.. Enumerable.Range(0, CurveCount).Select(bump), coupon, maturityYears, firstCallYears, callPrice, sigma]);

    private static double MedianMilliseconds(Action action, int runs)
    {
        var times = new double[runs];
        for (int i = 0; i < times.Length; i++)
        {
            var stopwatch = Stopwatch.StartNew();
            action();
            times[i] = stopwatch.Elapsed.TotalMilliseconds;
        }

        Array.Sort(times);
        return times[times.Length / 2];
    }
}
