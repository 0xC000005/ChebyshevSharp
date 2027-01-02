using System.Diagnostics;

namespace AmericanOptionDynamicChebyshev;

public static class Program
{
    private static readonly RegressionMonteCarloSettings LsmSettings = new(PathCount: 12_000, Seed: 8675309);
    private static readonly LspiSettings PolicyIterationSettings = new(PathCount: 12_000, Seed: 13579);

    public static void Main(string[]? args = null)
    {
        args ??= [];
        AmericanOptionRequest request = AmericanOptionScenarios.StandardPut();
        var referencePricer = new QlNetAmericanOptionReferencePricer();
        _ = referencePricer.Price(request); // Warm up, so the timing leaves out start-up cost.
        var referenceTimer = Stopwatch.StartNew();
        AmericanOptionResult reference = referencePricer.Price(request);
        referenceTimer.Stop();

        var lsmTimer = Stopwatch.StartNew();
        RegressionMonteCarloResult lsm = new LongstaffSchwartzAmericanOptionPricer().Price(request, LsmSettings);
        lsmTimer.Stop();
        var lspiTimer = Stopwatch.StartNew();
        LspiResult lspi = new LspiAmericanOptionPricer().Price(request, PolicyIterationSettings);
        lspiTimer.Stop();

        DynamicChebyshevAmericanOptionModel model =
            new DynamicChebyshevAmericanOptionPricer().Build(request, new DynamicChebyshevSettings());
        DynamicChebyshevEvaluation chebyshev = model.Evaluate(request.Spot);

        Console.WriteLine("American option Dynamic Chebyshev case study");
        Console.WriteLine($"Contract:             exercise today or on any of {request.ExerciseSteps} later dates");
        Console.WriteLine($"QLNet FD reference:   {reference.Price:F6}  delta {reference.Delta:F6}  gamma {reference.Gamma:F6}  ({referenceTimer.Elapsed.TotalMilliseconds:F0} ms)");
        Console.WriteLine($"European analytic:    {reference.EuropeanPrice:F6}");
        Console.WriteLine($"LSM regression:       {lsm.Price:F6} (se {lsm.StandardError:F6}, {lsmTimer.Elapsed.TotalMilliseconds:F0} ms)");
        Console.WriteLine($"Stanford-style LSPI:  {lspi.Price:F6} (se {lspi.StandardError:F6}, {lspiTimer.Elapsed.TotalMilliseconds:F0} ms, {lspi.PolicyIterations} policy iterations)");
        Console.WriteLine($"Dynamic Chebyshev:    {chebyshev.Price:F6}  delta {chebyshev.Delta:F6}  gamma {chebyshev.Gamma:F6}");
        Console.WriteLine($"  Build:              {model.BuildEvaluations} evaluations, {model.BuildTimeSeconds:F3} s");
        Console.WriteLine($"  Each later query:   {MeasureQueryMicroseconds(model):F3} us for price, delta and gamma");

        if (args.Contains("--case-assessment", StringComparer.OrdinalIgnoreCase))
        {
            Console.WriteLine();
            PrintCaseAssessment(request, referencePricer, model);
            PrintCallCheck(referencePricer);
        }

        if (args.Contains("--boundary-diagnostics", StringComparer.OrdinalIgnoreCase))
        {
            Console.WriteLine();
            PrintBoundaryDiagnostics(request, model);
        }

        if (args.Contains("--thesis-benchmark", StringComparer.OrdinalIgnoreCase))
        {
            Console.WriteLine();
            PrintThesisBenchmark();
        }
    }

    private static void PrintThesisBenchmark()
    {
        Console.WriteLine("Kan thesis Table 2.1 comparable benchmark");
        Console.WriteLine("n | S0 | thesis LS | thesis se | ChebyshevSharp LS | abs diff | rel diff");
        foreach (ThesisMaxCallRow row in ThesisMaxCallBenchmark.Run())
        {
            Console.WriteLine(
                $"{row.AssetCount} | " +
                $"{row.InitialSpot:F0} | " +
                $"{row.ThesisLongstaffSchwartz:F3} | " +
                $"{row.ThesisStandardError:F3} | " +
                $"{row.ChebyshevSharpLongstaffSchwartz:F3} | " +
                $"{row.AbsoluteDifference:F3} | " +
                $"{row.RelativeDifference:P3}");
        }
    }

    private static void PrintCaseAssessment(
        AmericanOptionRequest request,
        QlNetAmericanOptionReferencePricer referencePricer,
        DynamicChebyshevAmericanOptionModel model)
    {
        double[] spots = [82.0, 86.0, 90.0, 94.0, 98.0, 102.0, 106.0, 110.0, 114.0, 118.0];
        AmericanOptionResult[] references = spots.Select(spot => referencePricer.Price(request with { Spot = spot })).ToArray();
        var lsm = new LongstaffSchwartzAmericanOptionPricer();
        var lspi = new LspiAmericanOptionPricer();

        PrintCases("Dynamic Chebyshev", spots, references, model.Evaluate);
        PrintCases("Longstaff-Schwartz", spots, references,
            spot => Bumped(spot, s => lsm.Price(request with { Spot = s }, LsmSettings).Price));
        PrintCases("LSPI", spots, references,
            spot => Bumped(spot, s => lspi.Price(request with { Spot = s }, PolicyIterationSettings).Price));
    }

    private static void PrintCallCheck(QlNetAmericanOptionReferencePricer referencePricer)
    {
        AmericanOptionRequest call = AmericanOptionScenarios.StandardCall(dividendYield: 0.0);
        DynamicChebyshevAmericanOptionModel model =
            new DynamicChebyshevAmericanOptionPricer().Build(call, new DynamicChebyshevSettings());

        Console.WriteLine("Call without dividends against the exact European call");
        Console.WriteLine("Spot | European | Dynamic Chebyshev | error");
        foreach (double spot in new[] { 40.0, 70.0, 100.0, 150.0, 200.0, 250.0 })
        {
            double exact = referencePricer.Price(call with { Spot = spot }).EuropeanPrice;
            double price = model.Evaluate(spot).Price;
            Console.WriteLine($"{spot:F0} | {exact:F5} | {price:F5} | {price - exact:F6}");
        }
    }

    private static void PrintCases(
        string method,
        double[] spots,
        AmericanOptionResult[] references,
        Func<double, DynamicChebyshevEvaluation> evaluate)
    {
        Console.WriteLine($"{method} against QLNet");
        Console.WriteLine("Spot | QLNet price | price | error | QLNet delta | delta | error | QLNet gamma | gamma | error");
        for (int i = 0; i < spots.Length; i++)
        {
            AmericanOptionResult reference = references[i];
            DynamicChebyshevEvaluation value = evaluate(spots[i]);
            Console.WriteLine(
                $"{spots[i]:F0} | " +
                $"{reference.Price:F4} | {value.Price:F4} | {value.Price - reference.Price:F4} | " +
                $"{reference.Delta:F4} | {value.Delta:F4} | {value.Delta - reference.Delta:F4} | " +
                $"{reference.Gamma:F4} | {value.Gamma:F4} | {value.Gamma - reference.Gamma:F4}");
        }

        Console.WriteLine();
    }

    private static DynamicChebyshevEvaluation Bumped(double spot, Func<double, double> price)
    {
        const double bump = 0.5;
        double down = price(spot - bump);
        double mid = price(spot);
        double up = price(spot + bump);
        return new DynamicChebyshevEvaluation(mid, (up - down) / (2.0 * bump), (up - 2.0 * mid + down) / (bump * bump));
    }

    private static void PrintBoundaryDiagnostics(
        AmericanOptionRequest request,
        DynamicChebyshevAmericanOptionModel model)
    {
        Console.WriteLine($"Exercise boundary today: {model.ExerciseBoundary:F4}");
        Console.WriteLine("Spot | payoff h(S) | continuation C(S) | C(S)-h(S) | decision");
        foreach (double spot in new[] { 70.0, 75.0, 80.0, 82.0, 86.0, 90.0, 100.0, 110.0 })
        {
            double payoff = model.Payoff(spot);
            double continuation = model.Continuation(spot);
            Console.WriteLine(
                $"{spot:F0} | {payoff:F4} | {continuation:F4} | {continuation - payoff:F4} | {(continuation >= payoff ? "wait" : "exercise")}");
        }

        Console.WriteLine();
        Console.WriteLine("Nodes | Build s | boundary | price(82) | gamma(82) | price(100) | gamma(100)");
        foreach (int nodes in new[] { 41, 81, 121, 161, 201 })
        {
            DynamicChebyshevAmericanOptionModel refined = new DynamicChebyshevAmericanOptionPricer().Build(
                request, new DynamicChebyshevSettings(SpotNodeCount: nodes));
            DynamicChebyshevEvaluation near = refined.Evaluate(82.0);
            DynamicChebyshevEvaluation strike = refined.Evaluate(100.0);
            Console.WriteLine(
                $"{nodes} | {refined.BuildTimeSeconds:F2} | {refined.ExerciseBoundary:F4} | {near.Price:F5} | {near.Gamma:F5} | {strike.Price:F5} | {strike.Gamma:F5}");
        }
    }

    private static double MeasureQueryMicroseconds(DynamicChebyshevAmericanOptionModel model)
    {
        const int queries = 40_000;
        for (int i = 0; i < 2_000; i++)
        {
            _ = model.Evaluate(85.0 + i % 30);
        }

        var timer = Stopwatch.StartNew();
        for (int i = 0; i < queries; i++)
        {
            _ = model.Evaluate(85.0 + i % 30);
        }

        return timer.Elapsed.TotalMicroseconds / queries;
    }
}
