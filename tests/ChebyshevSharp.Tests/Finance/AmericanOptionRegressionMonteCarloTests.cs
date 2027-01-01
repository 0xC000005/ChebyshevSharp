using AmericanOptionDynamicChebyshev;

namespace ChebyshevSharp.Tests.Finance;

public sealed class AmericanOptionRegressionMonteCarloTests
{
    private static readonly IAmericanOptionReferencePricer ReferencePricer = new QlNetAmericanOptionReferencePricer();

    [Fact]
    public void Longstaff_schwartz_price_is_reproducible_for_fixed_seed()
    {
        AmericanOptionRequest request = AmericanOptionScenarios.StandardPut();
        var settings = new RegressionMonteCarloSettings(
            PathCount: 4_000,
            ExerciseSteps: 40,
            Seed: 12345);
        var pricer = new LongstaffSchwartzAmericanOptionPricer();

        RegressionMonteCarloResult first = pricer.Price(request, settings);
        RegressionMonteCarloResult second = pricer.Price(request, settings);

        Assert.Equal(first.Price, second.Price, precision: 12);
        Assert.Equal(first.StandardError, second.StandardError, precision: 12);
    }

    [Fact]
    public void Longstaff_schwartz_price_is_close_to_qlnet_reference_for_standard_put()
    {
        AmericanOptionRequest request = AmericanOptionScenarios.StandardPut();
        AmericanOptionResult reference = ReferencePricer.Price(request);
        var settings = new RegressionMonteCarloSettings(
            PathCount: 12_000,
            Seed: 8675309);
        var pricer = new LongstaffSchwartzAmericanOptionPricer();

        RegressionMonteCarloResult result = pricer.Price(request, settings);

        Assert.True(double.IsFinite(result.Price));
        Assert.True(double.IsFinite(result.StandardError));
        Assert.Equal(settings.PathCount, result.PathCount);
        Assert.Equal(settings.ExerciseSteps, result.ExerciseSteps);
        Assert.InRange(Math.Abs(result.Price - reference.Price), 0.0, 3.0 * result.StandardError);
        Assert.True(result.ExercisedPathFraction > 0.0);
        Assert.True(result.ExercisedPathFraction < 1.0);
    }

    [Fact]
    public void Longstaff_schwartz_is_never_worth_less_than_exercising_today()
    {
        RegressionMonteCarloResult result = new LongstaffSchwartzAmericanOptionPricer().Price(
            AmericanOptionScenarios.StandardPut(spot: 82.0),
            new RegressionMonteCarloSettings(PathCount: 12_000, Seed: 8675309));

        Assert.True(result.Price >= 18.0);
    }

    [Fact]
    public void Longstaff_schwartz_handles_call_payoff_and_degenerate_regression()
    {
        var pricer = new LongstaffSchwartzAmericanOptionPricer();
        var settings = new RegressionMonteCarloSettings(
            PathCount: 3,
            ExerciseSteps: 3,
            Seed: 31415);
        AmericanOptionRequest call = AmericanOptionScenarios.StandardCall(
            spot: 110.0,
            strike: 100.0,
            volatility: 0.0);

        RegressionMonteCarloResult result = pricer.Price(call, settings);

        Assert.True(double.IsFinite(result.Price));
        Assert.True(double.IsFinite(result.StandardError));
        Assert.Equal(settings.PathCount, result.PathCount);
        Assert.Equal(settings.ExerciseSteps, result.ExerciseSteps);
    }

    [Fact]
    public void Longstaff_schwartz_rejects_invalid_inputs()
    {
        AmericanOptionRequest request = AmericanOptionScenarios.StandardPut();
        var pricer = new LongstaffSchwartzAmericanOptionPricer();

        Assert.Throws<ArgumentException>(() =>
            pricer.Price(request with { MaturityDate = request.ValuationDate }, new RegressionMonteCarloSettings()));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            pricer.Price(request, new RegressionMonteCarloSettings(PathCount: 0)));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            pricer.Price(request, new RegressionMonteCarloSettings(ExerciseSteps: 0)));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            pricer.Price(request with { Right = (VanillaOptionRight)999 }, new RegressionMonteCarloSettings()));
    }
}
