using System.Diagnostics;
using ChebyshevSharp;
using MathNet.Numerics.Distributions;
using MathNet.Numerics.Integration;
using MathNet.Numerics.RootFinding;

namespace AmericanOptionDynamicChebyshev;

public sealed record DynamicChebyshevSettings(
    int SpotNodeCount = 201,
    double SpotLower = 40.0,
    double SpotUpper = 250.0);

public sealed record DynamicChebyshevResult(
    double Price,
    double Delta,
    double Gamma,
    int BuildEvaluations,
    double BuildTimeSeconds,
    int SpotNodeCount);

public sealed record DynamicChebyshevEvaluation(
    double Price,
    double Delta,
    double Gamma);

public sealed class DynamicChebyshevAmericanOptionModel
{
    private readonly AmericanOptionRequest _request;
    private readonly DynamicChebyshevSettings _settings;
    private readonly Func<double, int, double> _continuation;

    internal DynamicChebyshevAmericanOptionModel(
        AmericanOptionRequest request,
        DynamicChebyshevSettings settings,
        Func<double, int, double> continuation,
        double? exerciseBoundary,
        int buildEvaluations,
        double buildTimeSeconds)
    {
        _request = request;
        _settings = settings;
        _continuation = continuation;
        ExerciseBoundary = exerciseBoundary;
        BuildEvaluations = buildEvaluations;
        BuildTimeSeconds = buildTimeSeconds;
    }

    /// <summary>Spot where exercising today is worth as much as waiting; null when exercise never pays.</summary>
    public double? ExerciseBoundary { get; }

    public int BuildEvaluations { get; }

    public double BuildTimeSeconds { get; }

    public double Payoff(double spot)
    {
        ValidateSpot(spot);
        return DynamicChebyshevAmericanOptionPricer.Payoff(_request, spot);
    }

    public double Continuation(double spot)
    {
        ValidateSpot(spot);
        return _continuation(spot, 0);
    }

    public DynamicChebyshevEvaluation Evaluate(double spot)
    {
        ValidateSpot(spot);

        double payoff = Payoff(spot);
        double continuationAtSpot = Continuation(spot);
        bool continueAtSpot = continuationAtSpot >= payoff;

        double price = Math.Max(payoff, continuationAtSpot);
        double delta = continueAtSpot
            ? _continuation(spot, 1)
            : DynamicChebyshevAmericanOptionPricer.PayoffDelta(_request, spot);
        double gamma = continueAtSpot
            ? _continuation(spot, 2)
            : 0.0;

        return new DynamicChebyshevEvaluation(price, delta, gamma);
    }

    private void ValidateSpot(double spot)
    {
        if (spot < _settings.SpotLower || spot > _settings.SpotUpper)
        {
            throw new ArgumentOutOfRangeException(nameof(spot), "Spot must be inside the Dynamic Chebyshev spot domain.");
        }
    }
}

public sealed class DynamicChebyshevAmericanOptionPricer
{
    // The transition density beyond eight standard deviations is below 1e-14.
    private const double TailWidth = 8.0;

    // Enough for one panel of sixteen standard deviations. Too few points lose probability:
    // with 8 they miss a fifth of it, and the loss repeats at every step.
    private static readonly GaussLegendreRule Rule = new(-1.0, 1.0, 32);

    public DynamicChebyshevResult Price(
        AmericanOptionRequest request,
        DynamicChebyshevSettings settings)
    {
        DynamicChebyshevAmericanOptionModel model = Build(request, settings);
        DynamicChebyshevEvaluation evaluation = model.Evaluate(request.Spot);

        return new DynamicChebyshevResult(
            Price: evaluation.Price,
            Delta: evaluation.Delta,
            Gamma: evaluation.Gamma,
            BuildEvaluations: model.BuildEvaluations,
            BuildTimeSeconds: model.BuildTimeSeconds,
            SpotNodeCount: settings.SpotNodeCount);
    }

    public DynamicChebyshevAmericanOptionModel Build(
        AmericanOptionRequest request,
        DynamicChebyshevSettings settings)
    {
        Validate(request, settings);

        double maturityYears = (request.MaturityDate.Date - request.ValuationDate.Date).TotalDays / 365.0;
        double dt = maturityYears / request.ExerciseSteps;
        double discount = Math.Exp(-request.RiskFreeRate * dt);
        double drift = (request.RiskFreeRate - request.DividendYield - 0.5 * request.Volatility * request.Volatility) * dt;
        double diffusion = request.Volatility * Math.Sqrt(dt);

        var stopwatch = Stopwatch.StartNew();
        int buildEvaluations = 0;
        // At maturity the value is the payoff, whose kink is at the strike.
        Func<double, double> nextValue = spot => Payoff(request, spot);
        double? nextKink = request.Strike;
        ChebyshevApproximation? continuation = null;

        for (int step = request.ExerciseSteps - 1; step >= 0; step--)
        {
            Func<double, double> valueAtNextStep = nextValue;
            double? kink = nextKink;
            ChebyshevApproximation current = BuildContinuationApproximation(
                settings,
                spot => ContinuationValue(spot, drift, diffusion, discount, valueAtNextStep, kink));

            buildEvaluations += current.NEvaluations;
            Func<double, double> waiting = ExtendPastEdges(current, request.Right, settings);
            nextValue = spot => Math.Max(Payoff(request, spot), waiting(spot));
            nextKink = FindExerciseBoundary(request, settings, waiting);
            continuation = current;
        }

        stopwatch.Stop();

        ChebyshevApproximation first = continuation!;
        return new DynamicChebyshevAmericanOptionModel(
            request,
            settings,
            (spot, order) => first.Eval([spot], [order]),
            nextKink,
            buildEvaluations,
            stopwatch.Elapsed.TotalSeconds);
    }

    private static ChebyshevApproximation BuildContinuationApproximation(
        DynamicChebyshevSettings settings,
        Func<double, double> continuation)
    {
        var approximation = new ChebyshevApproximation(
            point => continuation(point[0]),
            domain: [[settings.SpotLower, settings.SpotUpper]],
            nNodes: [settings.SpotNodeCount],
            maxDerivativeOrder: 2);
        approximation.Build();
        return approximation;
    }

    /// <summary>
    /// Discounted expected value one step ahead. The next value function has a kink, so the
    /// integral is split there and each smooth side gets its own Gauss-Legendre rule.
    /// </summary>
    private static double ContinuationValue(
        double spot,
        double drift,
        double diffusion,
        double discount,
        Func<double, double> nextValue,
        double? kink)
    {
        double split = kink is double k
            ? Math.Clamp((Math.Log(k / spot) - drift) / diffusion, -TailWidth, TailWidth)
            : -TailWidth;
        return discount * (Panel(-TailWidth, split) + Panel(split, TailWidth));

        double Panel(double lower, double upper)
        {
            double half = 0.5 * (upper - lower);
            if (half == 0.0)
            {
                return 0.0;
            }

            double sum = 0.0;
            for (int i = 0; i < Rule.Order; i++)
            {
                double z = lower + half * (1.0 + Rule.GetAbscissa(i));
                sum += Rule.GetWeight(i) * Normal.PDF(0.0, 1.0, z) * nextValue(spot * Math.Exp(drift + diffusion * z));
            }

            return half * sum;
        }
    }

    /// <summary>
    /// The next spot can leave the domain. The value of waiting is close to a straight line far
    /// from the strike, so it continues along its slope at the edge. Holding it constant there
    /// would make the payoff win and lose the value of waiting.
    /// </summary>
    private static Func<double, double> ExtendPastEdges(
        ChebyshevApproximation approximation,
        VanillaOptionRight right,
        DynamicChebyshevSettings settings)
    {
        double lowerSlope = Slope(settings.SpotLower);
        double upperSlope = Slope(settings.SpotUpper);

        return spot =>
        {
            double edge = Math.Clamp(spot, settings.SpotLower, settings.SpotUpper);
            return approximation.Eval([edge], [0]) + (spot - edge) * (spot < edge ? lowerSlope : upperSlope);
        };

        // A put never gains when the spot rises, and a call never loses. Where the true slope is
        // almost zero, a small error can give it the wrong sign, and it then grows at every step.
        double Slope(double edge)
        {
            double slope = approximation.Eval([edge], [1]);
            return right == VanillaOptionRight.Put ? Math.Min(slope, 0.0) : Math.Max(slope, 0.0);
        }
    }

    /// <summary>
    /// The spot where continuation equals payoff, or null when exercise never pays inside the domain.
    /// Continuation wins at the strike, so the boundary lies between the strike and the
    /// deep in-the-money end of the domain.
    /// </summary>
    private static double? FindExerciseBoundary(
        AmericanOptionRequest request,
        DynamicChebyshevSettings settings,
        Func<double, double> continuation)
    {
        double deep = request.Right == VanillaOptionRight.Put ? settings.SpotLower : settings.SpotUpper;
        double Gap(double spot) => continuation(spot) - Payoff(request, spot);
        return Gap(deep) < 0.0 && Gap(request.Strike) > 0.0
            ? Brent.FindRoot(Gap, Math.Min(deep, request.Strike), Math.Max(deep, request.Strike), accuracy: 1e-8, maxIterations: 100)
            : null;
    }

    internal static double Payoff(AmericanOptionRequest request, double spot)
    {
        return request.Right switch
        {
            VanillaOptionRight.Call => Math.Max(spot - request.Strike, 0.0),
            VanillaOptionRight.Put => Math.Max(request.Strike - spot, 0.0),
            _ => throw new ArgumentOutOfRangeException(nameof(request), "Unsupported option right."),
        };
    }

    internal static double PayoffDelta(AmericanOptionRequest request, double spot)
    {
        return request.Right switch
        {
            VanillaOptionRight.Call => spot > request.Strike ? 1.0 : 0.0,
            VanillaOptionRight.Put => spot < request.Strike ? -1.0 : 0.0,
            _ => throw new ArgumentOutOfRangeException(nameof(request), "Unsupported option right."),
        };
    }

    private static void Validate(
        AmericanOptionRequest request,
        DynamicChebyshevSettings settings)
    {
        if (request.MaturityDate <= request.ValuationDate)
        {
            throw new ArgumentException("Maturity date must be after valuation date.", nameof(request));
        }

        if (request.ExerciseSteps <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(request), "Exercise steps must be positive.");
        }

        if (settings.SpotNodeCount < 3)
        {
            throw new ArgumentOutOfRangeException(nameof(settings), "Spot node count must be at least 3.");
        }

        if (settings.SpotLower <= 0.0 || settings.SpotUpper <= settings.SpotLower)
        {
            throw new ArgumentOutOfRangeException(nameof(settings), "Spot domain must satisfy 0 < lower < upper.");
        }

        if (request.Spot < settings.SpotLower || request.Spot > settings.SpotUpper)
        {
            throw new ArgumentOutOfRangeException(nameof(request), "Spot must be inside the Dynamic Chebyshev spot domain.");
        }

        if (request.Strike <= settings.SpotLower || request.Strike >= settings.SpotUpper)
        {
            throw new ArgumentOutOfRangeException(nameof(request), "Strike must be inside the Dynamic Chebyshev spot domain.");
        }
    }
}
