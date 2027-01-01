namespace ChebyshevSharp.Tests;

public class EmptyDomainTests
{
    private static double F(double[] x) => 0;

    public static TheoryData<Action> Calls => new()
    {
        () => new ChebyshevApproximation(F, [], Array.Empty<int>()),
        () => new ChebyshevApproximation(F, [], errorThreshold: 1e-3),
        () => ChebyshevApproximation.Nodes([], []),
        () => ChebyshevApproximation.FromValues([1], [], []),
        () => new ChebyshevSpline(F, [], Array.Empty<int>(), []),
        () => ChebyshevSpline.AutoKnots(F, [], []),
        () => ChebyshevSpline.WithSpecialPoints(F, [], [], nNodes: []),
        () => new ChebyshevSlider(F, [], [], [], []),
        () => new ChebyshevTT(F, [], []),
        () => ChebyshevTT.Nodes([], []),
        () => ChebyshevTT.FromValues([1], [], []),
        () => ChebyshevTT.WithAutoOrder(F, [], []),
    };

    [Theory]
    [MemberData(nameof(Calls), DisableDiscoveryEnumeration = true)]
    public void AModelNeedsADimension(Action call)
    {
        var error = Assert.Throws<ArgumentException>(call);
        Assert.Contains("at least one dimension", error.Message);
    }
}
