using QLNet;
using QDate = QLNet.Date;

namespace AmericanOptionDynamicChebyshev;

public enum VanillaOptionRight
{
    Call,
    Put,
}

public sealed record AmericanOptionRequest(
    DateTime ValuationDate,
    DateTime MaturityDate,
    VanillaOptionRight Right,
    double Spot,
    double Strike,
    double RiskFreeRate,
    double DividendYield,
    double Volatility,
    int ExerciseSteps = AmericanOptionScenarios.ExerciseSteps,
    int TimeSteps = 1460,
    int GridPoints = 1600);

public sealed record AmericanOptionResult(
    double Price,
    double EuropeanPrice,
    double EarlyExercisePremium,
    double Delta,
    double Gamma);

public interface IAmericanOptionReferencePricer
{
    AmericanOptionResult Price(AmericanOptionRequest request);
}

public sealed class QlNetAmericanOptionReferencePricer : IAmericanOptionReferencePricer
{
    private static readonly object QlNetLock = new();

    public AmericanOptionResult Price(AmericanOptionRequest request)
    {
        Validate(request);

        lock (QlNetLock)
        {
            double europeanPrice = PriceEuropeanOnly(request);
            VanillaOption option = BuildOption(request);

            // QLNet values waiting until the first scheduled date. The holder may also exercise
            // today, so the payoff wins where it is larger, along with its own slope.
            double continuation = option.NPV();
            double payoff = DynamicChebyshevAmericanOptionPricer.Payoff(request, request.Spot);
            bool exerciseNow = payoff > continuation;
            double price = exerciseNow ? payoff : continuation;

            return new AmericanOptionResult(
                Price: price,
                EuropeanPrice: europeanPrice,
                EarlyExercisePremium: price - europeanPrice,
                Delta: exerciseNow ? DynamicChebyshevAmericanOptionPricer.PayoffDelta(request, request.Spot) : option.delta(),
                Gamma: exerciseNow ? 0.0 : BumpedGamma(request, continuation));
        }
    }

    // QLNet's own Gamma is erratic close to the exercise boundary, so difference the value of
    // waiting instead. That value is smooth there; the option price is not.
    private static double BumpedGamma(AmericanOptionRequest request, double continuation)
    {
        double bump = 0.005 * request.Strike;
        double down = BuildOption(request with { Spot = request.Spot - bump }).NPV();
        double up = BuildOption(request with { Spot = request.Spot + bump }).NPV();
        return (up - 2.0 * continuation + down) / (bump * bump);
    }

    private static VanillaOption BuildOption(AmericanOptionRequest request)
    {
        QDate valuationDate = ToQlDate(request.ValuationDate);
        Settings.setEvaluationDate(valuationDate);

        int daysPerStep = TotalDays(request) / request.ExerciseSteps;
        var exerciseDates = Enumerable.Range(1, request.ExerciseSteps)
            .Select(step => valuationDate + step * daysPerStep)
            .ToList();
        var option = new VanillaOption(
            new PlainVanillaPayoff(ToQlOptionType(request.Right), request.Strike),
            new BermudanExercise(exerciseDates));
        option.setPricingEngine(
            new MakeFdBlackScholesVanillaEngine(BuildProcess(request, valuationDate))
                .withTGrid(request.TimeSteps)
                .withXGrid(request.GridPoints)
                .getAsPricingEngine());
        return option;
    }

    private static int TotalDays(AmericanOptionRequest request)
        => (request.MaturityDate.Date - request.ValuationDate.Date).Days;

    private static double PriceEuropeanOnly(AmericanOptionRequest request)
    {
        QDate valuationDate = ToQlDate(request.ValuationDate);
        QDate maturityDate = ToQlDate(request.MaturityDate);
        Settings.setEvaluationDate(valuationDate);

        GeneralizedBlackScholesProcess process = BuildProcess(request, valuationDate);
        StrikedTypePayoff payoff = new PlainVanillaPayoff(ToQlOptionType(request.Right), request.Strike);
        var option = new VanillaOption(payoff, new EuropeanExercise(maturityDate));
        option.setPricingEngine(new AnalyticEuropeanEngine(process));
        return option.NPV();
    }

    private static GeneralizedBlackScholesProcess BuildProcess(
        AmericanOptionRequest request,
        QDate valuationDate)
    {
        var calendar = new NullCalendar();
        var dayCounter = new Actual365Fixed();

        var spot = new Handle<Quote>(new SimpleQuote(request.Spot));
        var dividend = new Handle<YieldTermStructure>(
            new FlatForward(valuationDate, request.DividendYield, dayCounter));
        var riskFree = new Handle<YieldTermStructure>(
            new FlatForward(valuationDate, request.RiskFreeRate, dayCounter));
        var volatility = new Handle<BlackVolTermStructure>(
            new BlackConstantVol(valuationDate, calendar, request.Volatility, dayCounter));

        return new BlackScholesMertonProcess(spot, dividend, riskFree, volatility);
    }

    private static Option.Type ToQlOptionType(VanillaOptionRight right)
    {
        return right switch
        {
            VanillaOptionRight.Call => Option.Type.Call,
            VanillaOptionRight.Put => Option.Type.Put,
            _ => throw new ArgumentOutOfRangeException(nameof(right), right, "Unsupported option right."),
        };
    }

    private static void Validate(AmericanOptionRequest request)
    {
        if (request.MaturityDate <= request.ValuationDate)
        {
            throw new ArgumentException("Maturity date must be after valuation date.", nameof(request));
        }

        if (!double.IsFinite(request.Spot) || request.Spot <= 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(request), "Spot must be finite and positive.");
        }

        if (!double.IsFinite(request.Strike) || request.Strike <= 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(request), "Strike must be finite and positive.");
        }

        if (!double.IsFinite(request.RiskFreeRate))
        {
            throw new ArgumentOutOfRangeException(nameof(request), "Risk-free rate must be finite.");
        }

        if (!double.IsFinite(request.DividendYield))
        {
            throw new ArgumentOutOfRangeException(nameof(request), "Dividend yield must be finite.");
        }

        if (!double.IsFinite(request.Volatility) || request.Volatility <= 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(request), "Volatility must be finite and positive.");
        }

        if (request.TimeSteps <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(request), "Time steps must be positive.");
        }

        if (request.GridPoints <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(request), "Grid points must be positive.");
        }

        if (request.ExerciseSteps <= 0 || TotalDays(request) % request.ExerciseSteps != 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(request),
                "Exercise steps must divide the option's life into whole days.");
        }
    }

    private static QDate ToQlDate(DateTime date)
        => new(date.Day, date.Month, date.Year);
}

public static class AmericanOptionScenarios
{
    /// <summary>Exercise every five days over one year. Every method on the page prices this contract.</summary>
    public const int ExerciseSteps = 73;

    public static AmericanOptionRequest StandardPut(
        double spot = 100.0,
        double strike = 100.0,
        double riskFreeRate = 0.05,
        double dividendYield = 0.0,
        double volatility = 0.20)
    {
        DateTime valuationDate = new(2026, 5, 15);
        return new AmericanOptionRequest(
            ValuationDate: valuationDate,
            MaturityDate: valuationDate.AddYears(1),
            Right: VanillaOptionRight.Put,
            Spot: spot,
            Strike: strike,
            RiskFreeRate: riskFreeRate,
            DividendYield: dividendYield,
            Volatility: volatility);
    }

    public static AmericanOptionRequest StandardCall(
        double spot = 100.0,
        double strike = 100.0,
        double riskFreeRate = 0.05,
        double dividendYield = 0.02,
        double volatility = 0.20)
    {
        DateTime valuationDate = new(2026, 5, 15);
        return new AmericanOptionRequest(
            ValuationDate: valuationDate,
            MaturityDate: valuationDate.AddYears(1),
            Right: VanillaOptionRight.Call,
            Spot: spot,
            Strike: strike,
            RiskFreeRate: riskFreeRate,
            DividendYield: dividendYield,
            Volatility: volatility);
    }
}
