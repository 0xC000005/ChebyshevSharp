using FixedRateBondSurrogate;

FixedRateBondExample.Run(Console.Out);

public static class FixedRateBondExample
{
    public static void Run(TextWriter output)
        => Run(Environment.GetCommandLineArgs().Skip(1).ToArray(), output);

    public static void Run(string[] args, TextWriter output)
    {
        if (args is ["--compare"])
        {
            RunComparison(output);
            return;
        }

        RunPricingExample(output);
    }

    private static void RunPricingExample(TextWriter output)
    {
        YieldCurveFixture fixture = FixedRateBondMarketData.LoadDenseSemiannualCurveFixture();
        FixedRateBondRequest request = FixedRateBondMarketData.RegularThirtyYearFromDenseFixture(fixture);
        IFixedRateBondReferencePricer pricer = new QlNetFixedRateBondReferencePricer();
        FixedRateBondResult result = pricer.Price(request);
        FixedRateBondConventionSummary conventions = QlNetFixedRateBondReferencePricer.SupportedConventions;

        output.WriteLine("Fixed-rate bond reference pricer");
        output.WriteLine();
        output.WriteLine($"Curve fixture : {fixture.FixtureId}");
        output.WriteLine($"Curve date    : {fixture.Source.CurveDate:yyyy-MM-dd}");
        output.WriteLine($"Curve source  : {fixture.Source.Institution}");
        output.WriteLine($"Curve pillars : {request.ZeroCurve.Count}");
        output.WriteLine();
        output.WriteLine("Conventions");
        output.WriteLine($"Calendar       : {conventions.Calendar}");
        output.WriteLine($"Schedule       : {conventions.ScheduleFrequency}, {conventions.DateGeneration}");
        output.WriteLine($"Day counts     : coupon {conventions.CouponDayCount}, curve {conventions.CurveDayCount}");
        output.WriteLine($"Business days  : {conventions.BusinessDayConvention}");
        output.WriteLine($"Curve method   : {conventions.CurveInterpolation}, {conventions.CurveCompounding}");
        output.WriteLine();
        output.WriteLine($"Valuation date : {request.ValuationDate:yyyy-MM-dd}");
        output.WriteLine($"Effective date : {request.EffectiveDate:yyyy-MM-dd}");
        output.WriteLine($"Maturity date  : {request.MaturityDate:yyyy-MM-dd}");
        output.WriteLine($"Coupon         : {request.Coupon:P2}");
        output.WriteLine($"Notional       : {request.Notional:N2}");
        output.WriteLine();
        output.WriteLine($"Dirty price    : {result.DirtyPrice:F8}");
        output.WriteLine($"Clean price    : {result.CleanPrice:F8}");
        output.WriteLine($"Accrued amount : {result.AccruedAmount:F8}");
        output.WriteLine($"NPV            : {result.NetPresentValue:F8}");
        output.WriteLine($"Cashflows      : {result.Cashflows.Count}");
    }

    private static void RunComparison(TextWriter output)
    {
        Write("Any bond in the family: 60 rates, coupon and maturity", FixedRateBondComparison.RunAnyBond());
        Write("30-year bonds only: 60 rates and coupon", FixedRateBondComparison.RunThirtyYearBonds());

        output.WriteLine("Price change per basis point of the 10-year rate, 4.5% bond");
        CashflowBondPricer pricer = FixedRateBondComparison.CreatePricer();
        foreach (double years in new[] { 9.5, 10.0, 10.5, 11.0, 30.0 })
        {
            double[] point = [.. new double[CashflowBondPricer.CurveCount], 0.045, years];
            output.WriteLine($"{years,4:F1} years {pricer.Risk(point).Dv01[19],10:F4}");
        }

        output.WriteLine();
        output.WriteLine("Price of the 4.5% bond as its maturity moves by one day");
        output.WriteLine($"{"maturity",-12} {"first payment",14} {"last payment",14} {"price",10}");
        MaturityPrice[] rows =
        [
            .. FixedRateBondComparison.MaturityPrices(new DateTime(2039, 11, 9), 6),
            .. FixedRateBondComparison.MaturityPrices(new DateTime(2055, 2, 26), 5),
        ];
        foreach (MaturityPrice row in rows)
        {
            output.WriteLine($"{row.Maturity,-12:yyyy-MM-dd} {row.FirstPayment,14:yyyy-MM-dd} {row.LastPayment,14:yyyy-MM-dd} {row.Price,10:F4}");
        }

        void Write(string title, IReadOnlyList<FixedRateBondMethodResult> rows)
        {
            output.WriteLine($"{title}. Worst error over {FixedRateBondComparison.Points.Count} cases.");
            output.WriteLine($"{"Method",-36} {"price",9} {"DV01",9} {"build prices",13} {"ladder ms",10}");
            foreach (FixedRateBondMethodResult row in rows)
            {
                output.WriteLine($"{row.Method,-36} {row.PriceError,9:E1} {row.LadderError,9:P2} {row.BuildEvaluations,13:N0} {row.LadderMilliseconds,10:F4}");
            }

            output.WriteLine();
        }
    }
}
