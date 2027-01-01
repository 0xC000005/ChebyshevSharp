using CallableBondSurrogate;

namespace ChebyshevSharp.Tests.Finance;

public sealed class CallableBondPricerTests
{
    private static readonly CallableBondFullDimensionalWrapper Bond =
        CallableBondFullDimensionalWrapper.CreateDefault(new QlNetCallableBondReferencePricer());

    public static TheoryData<int> PointIndexes => [.. Enumerable.Range(0, CallableBondComparison.Points.Count)];

    [Theory]
    [MemberData(nameof(PointIndexes))]
    public void Tree_copy_returns_the_qlnet_price(int index)
    {
        double[] point = CallableBondComparison.Points[index].Coordinates;

        Assert.Equal(Bond.Price(point), new CallableTreePricer(Bond).Price(point), tolerance: 1e-10);
    }

    [Fact]
    public void Parallel_ladder_on_the_tree_copy_matches_serial_bumps_of_qlnet()
    {
        double[] point = CallableBondComparison.Points[3].Coordinates;
        double[] expected = CallableBondComparison.Dv01Ladder(Bond.Price, point, parallel: false);

        double[] actual = CallableBondComparison.Dv01Ladder(new CallableTreePricer(Bond).Price, point);

        for (int pillar = 0; pillar < expected.Length; pillar++)
        {
            Assert.Equal(expected[pillar], actual[pillar], tolerance: 1e-10);
        }
    }

    /// <summary>
    /// With a call price nobody would pay, the bond is worth its discounted cashflows.
    /// A wrong drift, variance or discount factor in the Hull-White step breaks this. The value is then
    /// uncapped at low rates, so this needs a wider range of rates than the default.
    /// </summary>
    [Theory]
    [MemberData(nameof(PointIndexes))]
    public void Dynamic_chebyshev_reprices_the_straight_bond_when_the_call_is_worthless(int index)
    {
        double[] point = (double[])CallableBondComparison.Points[index].Coordinates.Clone();
        double straight = new QlNetCallableBondReferencePricer().Price(Bond.ToRequest(point)).StraightDirtyPrice;
        point[63] = 1e6;

        Assert.Equal(straight, new DynamicChebyshevCallablePricer(Bond, stateWidth: 8.0).Price(point), tolerance: 5e-3);
    }

    [Theory]
    [MemberData(nameof(PointIndexes))]
    public void Dynamic_chebyshev_agrees_with_a_fine_tree(int index)
    {
        double[] point = CallableBondComparison.Points[index].Coordinates;
        double fineTree = new CallableTreePricer(Bond, treeTimeStepsOverride: 1_600).Price(point);

        Assert.Equal(fineTree, new DynamicChebyshevCallablePricer(Bond).Price(point), tolerance: 0.01);
    }

    [Fact]
    public void Curve_factors_survive_a_round_trip()
    {
        double[] factors = [60.0, 20.0, -15.0];

        double[] actual = CallableBondComparison.FitFactors(CallableBondComparison.FactorCurve(factors));

        for (int i = 0; i < factors.Length; i++)
        {
            Assert.Equal(factors[i], actual[i], tolerance: 1e-10);
        }
    }

    /// <summary>The conclusions printed in the case study, checked on one bond.</summary>
    [Fact]
    public void Comparison_supports_the_case_study()
    {
        Dictionary<string, CallableBondMethodResult> rows = CallableBondComparison
            .Run([CallableBondComparison.Points[0]], timingRuns: 1)
            .ToDictionary(row => row.Method);

        Assert.InRange(rows["Tree copy, 80 steps"].LadderErrorVsTree, 0.0, 1e-12);
        Assert.InRange(rows["Tree copy, 80 steps"].LadderErrorVsModel, 0.10, 0.15);
        Assert.InRange(rows["Tree copy, 1,600 steps"].LadderErrorVsModel, 0.0, 0.04);
        Assert.InRange(rows["Dynamic Chebyshev, 81 nodes"].LadderErrorVsModel, 0.0, 0.001);
        Assert.InRange(rows["Dynamic Chebyshev, 81 nodes"].PriceErrorVsModel, 0.0, 1e-3);
        Assert.InRange(rows["Curve-factor tensor train, 8 inputs"].LadderErrorVsTree, 0.2, double.MaxValue);
        Assert.InRange(rows["Global tensor train, 65 inputs"].LadderErrorVsTree, 0.2, double.MaxValue);
    }
}
