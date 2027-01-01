using System.Diagnostics;
using ChebyshevSharp;

namespace FixedRateBondSurrogate;

/// <summary>Worst errors of one method against QLNet, with its build cost and the time for one 60-pillar ladder.</summary>
public sealed record FixedRateBondMethodResult(
    string Method,
    double PriceError,
    double LadderError,
    int BuildEvaluations,
    double LadderMilliseconds);

/// <summary>First and last payment dates and price of the 4.5% bond for one maturity date.</summary>
public sealed record MaturityPrice(DateTime Maturity, DateTime FirstPayment, DateTime LastPayment, double Price);

public static class FixedRateBondComparison
{
    private const int CurveCount = CashflowBondPricer.CurveCount;

    private static readonly double[][] CurveDomain = [.. Enumerable.Repeat(new[] { -150.0, 150.0 }, CurveCount)];

    /// <summary>Bonds with different curves, coupons and maturities. The last two sit one week either side of a coupon date.</summary>
    public static IReadOnlyList<double[]> Points { get; } =
    [
        Point(0.045, 30.0, _ => 0.0),
        Point(0.08, 10.0, _ => 100.0),
        Point(0.02, 25.0, _ => -100.0),
        Point(0.12, 2.25, _ => 0.0),
        Point(0.12, 29.5, i => i % 2 == 0 ? 140.0 : -140.0),
        Point(0.065, 15.5, i => -120.0 + 240.0 * i / (CurveCount - 1)),
        Point(0.095, 20.25, i => 75.0 * Math.Sin((i + 1) * Math.PI / 8.0)),
        Point(0.045, 10.0 - 7.0 / 365.25, _ => 0.0),
        Point(0.045, 10.0 + 7.0 / 365.25, _ => 0.0),
    ];

    public static CashflowBondPricer CreatePricer()
        => new(new QlNetFixedRateBondReferencePricer(),
            FixedRateBondMarketData.RegularThirtyYearFromDenseFixture(FixedRateBondMarketData.LoadDenseSemiannualCurveFixture()));

    /// <summary>Price change per basis point of each curve pillar, by central differences.</summary>
    public static double[] Dv01Ladder(Func<double[], double> price, double[] point)
    {
        var ladder = new double[CurveCount];
        double[] bumped = (double[])point.Clone();
        for (int pillar = 0; pillar < CurveCount; pillar++)
        {
            bumped[pillar] = point[pillar] + 1.0;
            double up = price(bumped);
            bumped[pillar] = point[pillar] - 1.0;
            ladder[pillar] = (up - price(bumped)) / 2.0;
            bumped[pillar] = point[pillar];
        }

        return ladder;
    }

    /// <summary>Sum of absolute ladder errors divided by the sum of absolute reference entries.</summary>
    public static double LadderError(double[] actual, double[] expected)
        => actual.Zip(expected, (left, right) => Math.Abs(left - right)).Sum() / expected.Sum(Math.Abs);

    /// <summary>Methods that accept any bond in the family.</summary>
    public static IReadOnlyList<FixedRateBondMethodResult> RunAnyBond()
    {
        CashflowBondPricer exact = CreatePricer();
        ChebyshevTT global = FitAllInputs(exact.Price);
        return Measure(exact, Points,
        [
            ("Tensor train on all 62 inputs", global.Eval, point => Dv01Ladder(global.Eval, point), global.TotalBuildEvals),
        ]);
    }

    /// <summary>Methods built for one 30-year bond, tested on the curves of <see cref="Points"/>.</summary>
    public static IReadOnlyList<FixedRateBondMethodResult> RunOneBond()
    {
        CashflowBondPricer exact = CreatePricer();
        double coupon = Points[0][CurveCount];
        double maturity = Points[0][CurveCount + 1];
        double PriceCurve(double[] curve) => exact.Price([.. curve, coupon, maturity]);

        var tt = new ChebyshevTT(
            PriceCurve, CurveCount, CurveDomain, Enumerable.Repeat(5, CurveCount).ToArray(), maxRank: 6, tolerance: 1e-8, maxSweeps: 4);
        tt.Build(verbose: false, seed: 20260522);
        var slider = new ChebyshevSlider(
            (curve, _) => PriceCurve(curve), CurveCount, CurveDomain, Enumerable.Repeat(5, CurveCount).ToArray(),
            partition: [.. Enumerable.Range(0, CurveCount).Select(i => new[] { i })],
            pivotPoint: new double[CurveCount]);
        slider.Build(verbose: false);

        double TtPrice(double[] point) => tt.Eval(point[..CurveCount]);
        double SliderPrice(double[] point) => slider.Eval(point[..CurveCount], new int[CurveCount]);
        double[][] points = [.. Points.Select(point => (double[])[.. point[..CurveCount], coupon, maturity])];
        return Measure(exact, points,
        [
            ("Tensor train on 60 rates", TtPrice, point => Dv01Ladder(TtPrice, point), tt.TotalBuildEvals),
            ("Slider on 60 rates", SliderPrice, point => Dv01Ladder(SliderPrice, point), slider.TotalBuildEvals),
        ]);
    }

    /// <summary>Prices of the 4.5% bond on consecutive maturity dates.</summary>
    public static IReadOnlyList<MaturityPrice> MaturityPrices(DateTime first, int days)
    {
        var pricer = new QlNetFixedRateBondReferencePricer();
        FixedRateBondRequest bond = FixedRateBondMarketData.RegularThirtyYearFromDenseFixture(
            FixedRateBondMarketData.LoadDenseSemiannualCurveFixture());
        return [.. Enumerable.Range(0, days).Select(day =>
        {
            DateTime maturity = first.AddDays(day);
            FixedRateBondResult result = pricer.Price(bond with { MaturityDate = maturity });
            return new MaturityPrice(maturity, result.Cashflows[0].PaymentDate, result.Cashflows[^1].PaymentDate, result.DirtyPrice);
        })];
    }

    public static ChebyshevTT FitAllInputs(Func<double[], double> price)
    {
        double[][] domain = [.. CurveDomain, [0.0, 0.12], [2.0, 30.0]];
        var surrogate = new ChebyshevTT(
            price, domain.Length, domain, Enumerable.Repeat(3, domain.Length).ToArray(), maxRank: 6, tolerance: 1e-4, maxSweeps: 4);
        surrogate.Build(verbose: false, seed: 20260522);
        return surrogate;
    }

    private static FixedRateBondMethodResult[] Measure(
        CashflowBondPricer exact,
        IReadOnlyList<double[]> points,
        (string Name, Func<double[], double> Price, Func<double[], double[]> Ladder, int BuildEvaluations)[] fits)
    {
        var qlnet = new QlNetFixedRateBondReferencePricer();
        double Reference(double[] point) => qlnet.Price(exact.ToRequest(point)).DirtyPrice;
        double[] prices = [.. points.Select(Reference)];
        double[][] ladders = [.. points.Select(point => Dv01Ladder(Reference, point))];

        (string, Func<double[], double>, Func<double[], double[]>, int)[] methods =
        [
            ("QLNet, 120 prices", Reference, point => Dv01Ladder(Reference, point), 0),
            ("Cashflow formula, 120 prices", exact.Price, point => Dv01Ladder(exact.Price, point), 0),
            ("Cashflow formula, exact derivatives", exact.Price, point => exact.Risk(point).Dv01, 0),
            .. fits,
        ];
        return [.. methods.Select(method =>
        {
            (string name, Func<double[], double> price, Func<double[], double[]> ladder, int buildEvaluations) = method;
            return new FixedRateBondMethodResult(
                name,
                points.Select((point, i) => Math.Abs(price(point) - prices[i])).Max(),
                points.Select((point, i) => LadderError(ladder(point), ladders[i])).Max(),
                buildEvaluations,
                Milliseconds(() => ladder(points[0])));
        })];
    }

    private static double[] Point(double coupon, double maturityYears, Func<int, double> bump)
        => [.. Enumerable.Range(0, CurveCount).Select(bump), coupon, maturityYears];

    /// <summary>Median over nine loops of the mean time per call. Each loop runs for at least 100 ms.</summary>
    private static double Milliseconds(Action action)
    {
        var times = new double[9];
        for (int i = 0; i < times.Length; i++)
        {
            int calls = 0;
            var stopwatch = Stopwatch.StartNew();
            while (stopwatch.ElapsedMilliseconds < 100)
            {
                action();
                calls++;
            }

            times[i] = stopwatch.Elapsed.TotalMilliseconds / calls;
        }

        Array.Sort(times);
        return times[times.Length / 2];
    }
}
