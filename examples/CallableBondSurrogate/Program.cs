using CallableBondSurrogate;

CallableBondExample.Run(Environment.GetCommandLineArgs().Skip(1).ToArray(), Console.Out);

public static class CallableBondExample
{
    public static void Run(TextWriter output)
        => Run([], output);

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
        var pricer = new QlNetCallableBondReferencePricer();
        CallableBondRequest request = CallableBondScenarios.StandardThirtyYear();
        CallableBondResult result = pricer.Price(request);

        output.WriteLine("Callable fixed-rate bond reference pricer");
        output.WriteLine();
        output.WriteLine($"Valuation date : {request.ValuationDate:yyyy-MM-dd}");
        output.WriteLine($"Maturity date  : {request.MaturityDate:yyyy-MM-dd}");
        output.WriteLine($"First call     : {request.FirstCallDate:yyyy-MM-dd}");
        output.WriteLine($"Coupon         : {request.Coupon:P2}");
        output.WriteLine($"Call price     : {request.CallPrice:F4}");
        output.WriteLine($"Hull-White a   : {request.HullWhiteMeanReversion:F4}");
        output.WriteLine($"Hull-White sig : {request.HullWhiteSigma:F4}");
        output.WriteLine($"Tree steps     : {request.TreeTimeSteps}");
        output.WriteLine();
        output.WriteLine($"Callable dirty : {result.DirtyPrice:F8}");
        output.WriteLine($"Straight dirty : {result.StraightDirtyPrice:F8}");
        output.WriteLine($"Call option    : {result.EmbeddedCallValue:F8}");
        output.WriteLine($"Call dates     : {result.CallabilityCount}");
    }

    private static void RunComparison(TextWriter output)
    {
        output.WriteLine($"Worst error over {CallableBondComparison.Points.Count} bonds. DV01 is the full 60-pillar ladder.");
        output.WriteLine();
        output.WriteLine($"{"",-36} {"against the 80-step tree",25} {"against the model itself",25} {"ladder",9}");
        output.WriteLine($"{"Method",-36} {"price",13} {"DV01",11} {"price",13} {"DV01",11} {"ms",9}");
        foreach (CallableBondMethodResult row in CallableBondComparison.Run(CallableBondComparison.Points))
        {
            output.WriteLine(
                $"{row.Method,-36} {row.PriceErrorVsTree,13:E1} {row.LadderErrorVsTree,11:P2} " +
                $"{row.PriceErrorVsModel,13:E1} {row.LadderErrorVsModel,11:P2} {row.LadderMilliseconds,9:F1}");
        }
    }
}
