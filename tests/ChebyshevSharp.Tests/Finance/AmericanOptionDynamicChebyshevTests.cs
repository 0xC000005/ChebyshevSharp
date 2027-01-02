using System.Reflection;
using AmericanOptionDynamicChebyshev;
using MathNet.Numerics.Distributions;

namespace ChebyshevSharp.Tests.Finance;

public sealed class AmericanOptionDynamicChebyshevTests
{
    private static readonly IAmericanOptionReferencePricer ReferencePricer = new QlNetAmericanOptionReferencePricer();

    // Same independent calculation as AmericanOptionReferencePricerTests. Spot 82 is a few cents
    // above the exercise boundary, where an integral taken across the kink loses Gamma.
    [Theory]
    [InlineData(82.0, 18.00146, -0.94832, 0.02761)]
    [InlineData(86.0, 14.46960, -0.81396, 0.03433)]
    [InlineData(100.0, 6.08231, -0.41066, 0.02298)]
    public void Dynamic_chebyshev_matches_exact_price_and_greeks(double spot, double price, double delta, double gamma)
    {
        DynamicChebyshevResult result = new DynamicChebyshevAmericanOptionPricer().Price(
            AmericanOptionScenarios.StandardPut(spot), new DynamicChebyshevSettings());

        Assert.Equal(price, result.Price, 2e-5);
        Assert.Equal(delta, result.Delta, 2e-5);
        Assert.Equal(gamma, result.Gamma, 2e-5);
    }

    [Fact]
    public void Gamma_beside_the_exercise_boundary_converges_with_nodes()
    {
        double[] errors = new[] { 41, 81, 121, 161 }
            .Select(nodes => new DynamicChebyshevAmericanOptionPricer().Price(
                AmericanOptionScenarios.StandardPut(82.0),
                new DynamicChebyshevSettings(SpotNodeCount: nodes)))
            .Select(result => Math.Abs(result.Gamma - 0.02761))
            .ToArray();

        Assert.True(errors[1] < 0.5 * errors[0], string.Join(", ", errors));
        Assert.True(errors[2] < 0.5 * errors[1], string.Join(", ", errors));
        Assert.True(errors[3] < 2e-5, string.Join(", ", errors));
    }

    // Waiting is always at least as good for a call without dividends, and for a put when the
    // interest rate is zero. Both are then worth the European option, which has a formula.
    [Theory]
    [InlineData(VanillaOptionRight.Call, 0.05, 0.00)]
    [InlineData(VanillaOptionRight.Put, 0.00, 0.05)]
    public void Option_never_exercised_early_matches_black_scholes_over_the_whole_range(
        VanillaOptionRight right, double rate, double dividendYield)
    {
        AmericanOptionRequest request = AmericanOptionScenarios.StandardPut(
            riskFreeRate: rate, dividendYield: dividendYield) with
        { Right = right };
        var settings = new DynamicChebyshevSettings();

        DynamicChebyshevAmericanOptionModel model = new DynamicChebyshevAmericanOptionPricer().Build(request, settings);

        Assert.Null(model.ExerciseBoundary);
        for (double spot = settings.SpotLower; spot <= settings.SpotUpper; spot += 2.5)
        {
            (double price, double delta, double gamma) = BlackScholes(request with { Spot = spot });
            DynamicChebyshevEvaluation value = model.Evaluate(spot);
            Assert.Equal(price, value.Price, 2e-5);
            Assert.Equal(delta, value.Delta, 2e-5);
            Assert.Equal(gamma, value.Gamma, 1e-4);
        }
    }

    // Far above the strike, exercising a put early adds almost nothing. With many dates, a small
    // error in the slope at the edge of the range is repeated at every step.
    [Theory]
    [InlineData(200.0)]
    [InlineData(250.0)]
    public void Put_with_daily_exercise_stays_near_the_european_value_at_high_spots(double spot)
    {
        AmericanOptionRequest request = AmericanOptionScenarios.StandardPut(spot) with { ExerciseSteps = 365 };

        DynamicChebyshevResult result = new DynamicChebyshevAmericanOptionPricer().Price(
            request, new DynamicChebyshevSettings());

        Assert.Equal(BlackScholes(request).Price, result.Price, 1e-4);
    }

    [Fact]
    public void Exercise_dates_come_from_the_contract()
    {
        AmericanOptionRequest request = AmericanOptionScenarios.StandardPut() with { ExerciseSteps = 1 };

        DynamicChebyshevResult result = new DynamicChebyshevAmericanOptionPricer().Price(
            request, new DynamicChebyshevSettings());

        // With one date, at maturity, waiting is worth the European put.
        Assert.Equal(BlackScholes(request).Price, result.Price, 2e-5);
    }

    /// <summary>European price, Delta and Gamma for an option with one year to run.</summary>
    private static (double Price, double Delta, double Gamma) BlackScholes(AmericanOptionRequest r)
    {
        double sign = r.Right == VanillaOptionRight.Call ? 1.0 : -1.0;
        double d1 = (Math.Log(r.Spot / r.Strike) + r.RiskFreeRate - r.DividendYield) / r.Volatility + 0.5 * r.Volatility;
        double delta = sign * Math.Exp(-r.DividendYield) * Normal.CDF(0.0, 1.0, sign * d1);
        double strike = sign * r.Strike * Math.Exp(-r.RiskFreeRate) * Normal.CDF(0.0, 1.0, sign * (d1 - r.Volatility));
        double gamma = Math.Exp(-r.DividendYield) * Normal.PDF(0.0, 1.0, d1) / (r.Spot * r.Volatility);
        return (r.Spot * delta - strike, delta, gamma);
    }

    [Fact]
    public void Call_with_dividends_matches_the_reference()
    {
        AmericanOptionRequest request = AmericanOptionScenarios.StandardCall(dividendYield: 0.08);

        DynamicChebyshevResult result = new DynamicChebyshevAmericanOptionPricer().Price(
            request, new DynamicChebyshevSettings());
        AmericanOptionResult reference = ReferencePricer.Price(request);

        Assert.True(reference.EarlyExercisePremium > 0.1);
        Assert.Equal(reference.Price, result.Price, 1e-4);
        Assert.Equal(reference.Delta, result.Delta, 1e-4);
        Assert.Equal(reference.Gamma, result.Gamma, 1e-4);
    }

    [Fact]
    public void Dynamic_chebyshev_is_reproducible_for_fixed_inputs()
    {
        AmericanOptionRequest request = AmericanOptionScenarios.StandardPut() with { ExerciseSteps = 40 };
        var settings = new DynamicChebyshevSettings(
            SpotNodeCount: 61,
            SpotLower: 5.0,
            SpotUpper: 250.0);
        var pricer = new DynamicChebyshevAmericanOptionPricer();

        DynamicChebyshevResult first = pricer.Price(request, settings);
        DynamicChebyshevResult second = pricer.Price(request, settings);

        Assert.Equal(first.Price, second.Price, precision: 12);
        Assert.Equal(first.Delta, second.Delta, precision: 12);
        Assert.Equal(first.Gamma, second.Gamma, precision: 12);
    }

    [Fact]
    public void Dynamic_chebyshev_model_reuses_build_for_spot_grid_evaluation()
    {
        AmericanOptionRequest request = AmericanOptionScenarios.StandardPut() with { ExerciseSteps = 40 };
        var settings = new DynamicChebyshevSettings(
            SpotNodeCount: 61,
            SpotLower: 5.0,
            SpotUpper: 250.0);
        var pricer = new DynamicChebyshevAmericanOptionPricer();

        DynamicChebyshevAmericanOptionModel model = pricer.Build(request, settings);
        DynamicChebyshevEvaluation atRequestSpot = model.Evaluate(request.Spot);
        DynamicChebyshevResult direct = pricer.Price(request, settings);
        DynamicChebyshevEvaluation lowSpot = model.Evaluate(95.0);
        DynamicChebyshevEvaluation highSpot = model.Evaluate(105.0);

        Assert.Equal(direct.Price, atRequestSpot.Price, precision: 12);
        Assert.Equal(direct.Delta, atRequestSpot.Delta, precision: 12);
        Assert.Equal(direct.Gamma, atRequestSpot.Gamma, precision: 12);
        Assert.True(highSpot.Price < lowSpot.Price);
    }

    [Fact]
    public void Dynamic_chebyshev_handles_high_dividend_call_exercise_region()
    {
        AmericanOptionRequest request = AmericanOptionScenarios.StandardCall(
            spot: 180.0,
            strike: 100.0,
            riskFreeRate: 0.01,
            dividendYield: 0.25,
            volatility: 0.20) with
        { ExerciseSteps = 30 };
        var settings = new DynamicChebyshevSettings(
            SpotNodeCount: 51,
            SpotLower: 5.0,
            SpotUpper: 250.0);

        DynamicChebyshevAmericanOptionModel model = new DynamicChebyshevAmericanOptionPricer().Build(request, settings);
        DynamicChebyshevEvaluation evaluation = model.Evaluate(220.0);

        Assert.True(double.IsFinite(evaluation.Price));
        Assert.True(evaluation.Price >= 120.0);
        Assert.InRange(evaluation.Delta, 0.0, 1.0);
    }

    [Fact]
    public void Dynamic_chebyshev_rejects_invalid_inputs()
    {
        AmericanOptionRequest request = AmericanOptionScenarios.StandardPut();
        var settings = new DynamicChebyshevSettings();
        var pricer = new DynamicChebyshevAmericanOptionPricer();

        Assert.Throws<ArgumentException>(() =>
            pricer.Price(request with { MaturityDate = request.ValuationDate }, settings));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            pricer.Price(request with { ExerciseSteps = 0 }, settings));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            pricer.Price(request, settings with { SpotNodeCount = 2 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            pricer.Price(request, settings with { SpotLower = 0.0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            pricer.Price(request with { Spot = 500.0 }, settings));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            pricer.Price(request with { Strike = 300.0 }, settings));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            pricer.Price(request with { Right = (VanillaOptionRight)999 }, settings));
    }

    [Fact]
    public void Dynamic_chebyshev_model_rejects_out_of_domain_evaluation()
    {
        AmericanOptionRequest request = AmericanOptionScenarios.StandardPut() with { ExerciseSteps = 20 };
        var settings = new DynamicChebyshevSettings(
            SpotNodeCount: 41,
            SpotLower: 5.0,
            SpotUpper: 250.0);
        DynamicChebyshevAmericanOptionModel model = new DynamicChebyshevAmericanOptionPricer().Build(request, settings);

        Assert.Throws<ArgumentOutOfRangeException>(() => model.Evaluate(300.0));
    }

    [Fact]
    public void Dynamic_payoff_delta_rejects_unsupported_option_right_defensively()
    {
        MethodInfo method = typeof(DynamicChebyshevAmericanOptionPricer)
            .GetMethod("PayoffDelta", BindingFlags.Static | BindingFlags.NonPublic)!;
        AmericanOptionRequest request = AmericanOptionScenarios.StandardPut() with
        {
            Right = (VanillaOptionRight)999,
        };

        TargetInvocationException exception = Assert.Throws<TargetInvocationException>(() =>
            method.Invoke(null, [request, request.Spot]));

        Assert.IsType<ArgumentOutOfRangeException>(exception.InnerException);
    }
}
