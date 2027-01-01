using System.Collections.Concurrent;

namespace FixedRateBondSurrogate;

/// <summary>Price and exact first derivatives. Curve entries are per basis point of each pillar.</summary>
public sealed record BondRisk(double Price, double[] Dv01, double CouponDerivative, double[] CouponDv01);

/// <summary>
/// Exact price of the bond as a sum of discounted cashflows. QLNet builds the schedule once per maturity date.
/// A point holds 60 zero-rate bumps in basis points, then the coupon and the maturity in years.
/// </summary>
public sealed class CashflowBondPricer(IFixedRateBondReferencePricer pricer, FixedRateBondRequest baseRequest)
{
    public const int CurveCount = 60;
    public const int DimensionCount = CurveCount + 2;

    private readonly double[] _pillarTimes = [.. baseRequest.ZeroCurve.Select(pillar => Time(baseRequest, pillar.Date))];
    private readonly ConcurrentDictionary<DateTime, Payment[]> _schedules = new();

    public double Price(double[] point)
    {
        double price = 0.0;
        foreach (Payment payment in Schedule(point))
        {
            price += payment.Amount(point[CurveCount]) * Discount(payment, point);
        }

        return price;
    }

    public BondRisk Risk(double[] point)
    {
        double price = 0.0;
        double couponDerivative = 0.0;
        var dv01 = new double[CurveCount];
        var couponDv01 = new double[CurveCount];
        foreach (Payment payment in Schedule(point))
        {
            double discount = Discount(payment, point);
            double amount = payment.Amount(point[CurveCount]);
            price += amount * discount;
            couponDerivative += payment.PerUnitCoupon * discount;

            // Pillar 0 is the valuation date, which is not bumped.
            AddRateSensitivity(payment.UpperPillar - 1, 1.0 - payment.UpperWeight);
            AddRateSensitivity(payment.UpperPillar, payment.UpperWeight);

            void AddRateSensitivity(int pillar, double weight)
            {
                if (pillar > 0)
                {
                    double perBasisPoint = -payment.Time * weight * discount * 1e-4;
                    dv01[pillar - 1] += amount * perBasisPoint;
                    couponDv01[pillar - 1] += payment.PerUnitCoupon * perBasisPoint;
                }
            }
        }

        return new BondRisk(price, dv01, couponDerivative, couponDv01);
    }

    /// <summary>The same bond and curve as a request for the reference pricer.</summary>
    public FixedRateBondRequest ToRequest(double[] point) => baseRequest with
    {
        Coupon = point[CurveCount],
        MaturityDate = MaturityDate(point),
        ZeroCurve = [.. baseRequest.ZeroCurve.Select((pillar, i) => pillar with { ZeroRate = Rate(i, point) })],
    };

    private Payment[] Schedule(double[] point)
        => _schedules.GetOrAdd(MaturityDate(point), maturity =>
        {
            // With a coupon of 1, each coupon cashflow is the amount paid per unit of coupon.
            double scale = 100.0 / baseRequest.Notional;
            return [.. pricer.Price(baseRequest with { Coupon = 1.0, MaturityDate = maturity }).Cashflows
                .Where(cashflow => !cashflow.HasOccurred)
                .Select(cashflow => ToPayment(cashflow.PaymentDate, scale * cashflow.Amount, cashflow.IsCoupon))];
        });

    private Payment ToPayment(DateTime date, double amount, bool isCoupon)
    {
        double time = Time(baseRequest, date);
        int upper = Array.FindIndex(_pillarTimes, pillarTime => pillarTime >= time);
        double weight = (time - _pillarTimes[upper - 1]) / (_pillarTimes[upper] - _pillarTimes[upper - 1]);
        return new Payment(time, isCoupon ? amount : 0.0, isCoupon ? 0.0 : amount, upper, weight);
    }

    private double Discount(Payment payment, double[] point)
    {
        double lower = Rate(payment.UpperPillar - 1, point);
        double upper = Rate(payment.UpperPillar, point);
        return Math.Exp(-payment.Time * (lower + payment.UpperWeight * (upper - lower)));
    }

    private double Rate(int pillar, double[] point)
        => baseRequest.ZeroCurve[pillar].ZeroRate + (pillar == 0 ? 0.0 : point[pillar - 1] * 1e-4);

    private DateTime MaturityDate(double[] point)
        => baseRequest.ValuationDate.AddDays(Math.Round(365.25 * point[CurveCount + 1]));

    private static double Time(FixedRateBondRequest request, DateTime date)
        => (date - request.ValuationDate).TotalDays / 365.0;

    private sealed record Payment(double Time, double PerUnitCoupon, double Principal, int UpperPillar, double UpperWeight)
    {
        public double Amount(double coupon) => Principal + coupon * PerUnitCoupon;
    }
}
