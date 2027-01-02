using AmericanOptionDynamicChebyshev;

namespace ChebyshevSharp.Tests.Finance;

public sealed class AmericanOptionReferencePricerTests
{
    private static readonly IAmericanOptionReferencePricer Pricer = new QlNetAmericanOptionReferencePricer();

    [Fact]
    public void American_put_reference_price_is_finite_and_above_european_put()
    {
        AmericanOptionRequest request = AmericanOptionScenarios.StandardPut();

        AmericanOptionResult result = Pricer.Price(request);

        Assert.True(double.IsFinite(result.Price));
        Assert.True(double.IsFinite(result.EuropeanPrice));
        Assert.True(result.Price >= result.EuropeanPrice - 1e-10);
        Assert.True(result.EarlyExercisePremium >= -1e-10);
    }

    [Fact]
    public void Non_dividend_american_call_matches_european_call()
    {
        AmericanOptionRequest request = AmericanOptionScenarios.StandardCall(dividendYield: 0.0);

        AmericanOptionResult result = Pricer.Price(request);

        Assert.InRange(Math.Abs(result.Price - result.EuropeanPrice), 0.0, 1e-3);
        Assert.InRange(Math.Abs(result.EarlyExercisePremium), 0.0, 1e-3);
    }

    // Exact values for exercise on 73 equally spaced dates, from a separate calculation: the
    // Black-Scholes transition integrated against the value on a log grid, converged to five digits.
    [Theory]
    [InlineData(86.0, 14.46960, -0.81396, 0.03433)]
    [InlineData(100.0, 6.08231, -0.41066, 0.02298)]
    public void Reference_matches_an_independent_calculation(double spot, double price, double delta, double gamma)
    {
        AmericanOptionResult result = Pricer.Price(AmericanOptionScenarios.StandardPut(spot));

        Assert.Equal(price, result.Price, 5e-5);
        Assert.Equal(delta, result.Delta, 5e-5);
        Assert.Equal(gamma, result.Gamma, 5e-5);
    }

    [Fact]
    public void Reference_gamma_is_reliable_beside_the_exercise_boundary()
    {
        AmericanOptionResult result = Pricer.Price(AmericanOptionScenarios.StandardPut(spot: 82.0));

        Assert.Equal(18.00146, result.Price, 5e-5);
        Assert.Equal(-0.94832, result.Delta, 5e-4);
        Assert.Equal(0.02761, result.Gamma, 1e-4);
    }

    // Spot and strike in other units: the price scales with them and Gamma scales inversely.
    [Fact]
    public void Reference_does_not_depend_on_the_currency_unit()
    {
        AmericanOptionResult result = Pricer.Price(AmericanOptionScenarios.StandardPut(spot: 0.25, strike: 0.25));

        Assert.Equal(6.08231, 400.0 * result.Price, 5e-5);
        Assert.Equal(-0.41066, result.Delta, 5e-5);
        Assert.Equal(0.02298, result.Gamma / 400.0, 5e-5);
    }

    [Fact]
    public void Reference_exercises_today_when_the_payoff_is_worth_more()
    {
        AmericanOptionResult result = Pricer.Price(AmericanOptionScenarios.StandardPut(spot: 80.0));

        Assert.Equal(20.0, result.Price);
        Assert.Equal(-1.0, result.Delta);
        Assert.Equal(0.0, result.Gamma);
    }

    [Fact]
    public void American_put_reference_greeks_have_expected_signs()
    {
        AmericanOptionResult result = Pricer.Price(AmericanOptionScenarios.StandardPut());

        Assert.True(double.IsFinite(result.Delta));
        Assert.True(double.IsFinite(result.Gamma));
        Assert.InRange(result.Delta, -1.0, 0.0);
        Assert.True(result.Gamma > 0.0);
    }

    [Fact]
    public void Put_price_moves_monotonically_with_spot_and_volatility()
    {
        AmericanOptionResult lowSpot = Pricer.Price(AmericanOptionScenarios.StandardPut(spot: 95.0));
        AmericanOptionResult highSpot = Pricer.Price(AmericanOptionScenarios.StandardPut(spot: 105.0));
        AmericanOptionResult lowVolatility = Pricer.Price(AmericanOptionScenarios.StandardPut(volatility: 0.15));
        AmericanOptionResult highVolatility = Pricer.Price(AmericanOptionScenarios.StandardPut(volatility: 0.30));

        Assert.True(highSpot.Price < lowSpot.Price);
        Assert.True(highVolatility.Price > lowVolatility.Price);
    }

    [Fact]
    public void Reference_pricer_rejects_invalid_inputs()
    {
        AmericanOptionRequest request = AmericanOptionScenarios.StandardPut();

        Assert.Throws<ArgumentException>(() =>
            Pricer.Price(request with { MaturityDate = request.ValuationDate }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            Pricer.Price(request with { Spot = 0.0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            Pricer.Price(request with { Strike = 0.0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            Pricer.Price(request with { RiskFreeRate = double.NaN }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            Pricer.Price(request with { DividendYield = double.PositiveInfinity }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            Pricer.Price(request with { Volatility = 0.0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            Pricer.Price(request with { TimeSteps = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            Pricer.Price(request with { GridPoints = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            Pricer.Price(request with { ExerciseSteps = 50 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            Pricer.Price(request with { Right = (VanillaOptionRight)999 }));
    }
}
