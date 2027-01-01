using FixedRateBondSurrogate;

namespace ChebyshevSharp.Tests.Finance;

public sealed class CashflowBondPricerTests
{
    private static readonly CashflowBondPricer Pricer = FixedRateBondComparison.CreatePricer();

    public static TheoryData<int> PointIndexes => [.. Enumerable.Range(0, FixedRateBondComparison.Points.Count)];

    [Theory]
    [MemberData(nameof(PointIndexes))]
    public void Price_and_rate_ladder_match_qlnet(int index)
    {
        double[] point = FixedRateBondComparison.Points[index];
        var qlnet = new QlNetFixedRateBondReferencePricer();
        double Reference(double[] x) => qlnet.Price(Pricer.ToRequest(x)).DirtyPrice;
        double[] expected = FixedRateBondComparison.Dv01Ladder(Reference, point);

        BondRisk risk = Pricer.Risk(point);

        Assert.Equal(Reference(point), risk.Price, tolerance: 1e-11);
        Assert.Equal(risk.Price, Pricer.Price(point), tolerance: 1e-12);
        for (int pillar = 0; pillar < expected.Length; pillar++)
        {
            Assert.Equal(expected[pillar], risk.Dv01[pillar], tolerance: 1e-6);
        }
    }

    /// <summary>The price is linear in the coupon, so these differences are exact up to rounding.</summary>
    [Fact]
    public void Coupon_derivatives_match_the_change_from_a_different_coupon()
    {
        double[] point = FixedRateBondComparison.Points[6];
        double[] other = (double[])point.Clone();
        other[CashflowBondPricer.CurveCount] -= 0.05;

        BondRisk risk = Pricer.Risk(point);
        BondRisk otherRisk = Pricer.Risk(other);

        Assert.Equal((risk.Price - otherRisk.Price) / 0.05, risk.CouponDerivative, tolerance: 1e-9);
        for (int pillar = 0; pillar < risk.Dv01.Length; pillar++)
        {
            Assert.Equal((risk.Dv01[pillar] - otherRisk.Dv01[pillar]) / 0.05, risk.CouponDv01[pillar], tolerance: 1e-12);
        }
    }

    [Fact]
    public void Price_is_per_hundred_of_face_value()
    {
        FixedRateBondRequest large = FixedRateBondMarketData.RegularThirtyYearFromDenseFixture(
            FixedRateBondMarketData.LoadDenseSemiannualCurveFixture(), notional: 2_500_000.0);
        double[] point = FixedRateBondComparison.Points[0];

        Assert.Equal(Pricer.Price(point), new CashflowBondPricer(new QlNetFixedRateBondReferencePricer(), large).Price(point), tolerance: 1e-9);
    }

    /// <summary>The case study's example of why a smooth fit in maturity fails.</summary>
    [Fact]
    public void One_day_of_maturity_can_move_the_price_by_a_fifth_of_a_point()
    {
        IReadOnlyList<MaturityPrice> prices = FixedRateBondComparison.MaturityPrices(new DateTime(2055, 2, 28), 2);

        Assert.InRange(prices[1].Price - prices[0].Price, 0.20, 0.22);
    }
}
