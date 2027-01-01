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

    /// <summary>The main conclusion of the case study. Run the example with --compare for the full table.</summary>
    [Fact]
    public void Coarse_tree_ladder_is_wrong_and_dynamic_chebyshev_ladder_is_converged()
    {
        double[] point = CallableBondComparison.Points[0].Coordinates;
        Func<double[], double> price = new DynamicChebyshevCallablePricer(Bond).Price;
        Func<double[], double> converged = new DynamicChebyshevCallablePricer(Bond, stateNodes: 161, quadratureOrder: 64, stateWidth: 8.0).Price;

        double[] ladder = CallableBondComparison.Dv01Ladder(price, point);
        double[] treeLadder = CallableBondComparison.Dv01Ladder(new CallableTreePricer(Bond).Price, point);

        Assert.InRange(CallableBondComparison.LadderError(treeLadder, ladder), 0.10, 0.15);
        Assert.Equal(converged(point), price(point), tolerance: 1e-3);

        int largest = Array.IndexOf(ladder, ladder.MaxBy(Math.Abs));
        double[] up = (double[])point.Clone();
        double[] down = (double[])point.Clone();
        up[largest] += 1.0;
        down[largest] -= 1.0;
        double expected = (converged(up) - converged(down)) / 2.0;
        Assert.Equal(expected, ladder[largest], tolerance: 1e-3 * Math.Abs(expected));
    }
}
