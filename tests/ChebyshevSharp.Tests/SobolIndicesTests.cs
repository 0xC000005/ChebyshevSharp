using ChebyshevSharp.Tests.Helpers;
using MathNet.Numerics;
using MathNet.Numerics.Distributions;

namespace ChebyshevSharp.Tests;

// ======================================================================
// TestApproxSobolIndices (Phase 6 Task 6)
// ======================================================================

public class TestApproxSobolIndices
{
    [Fact]
    public void Test_additive_function_first_order_sums_to_one()
    {
        // f(x, y) = sin(x) + cos(y) — additive, no interaction term.
        // FirstOrder[0] + FirstOrder[1] ≈ 1; both TotalOrder ≈ FirstOrder (no mixing).
        static double F(double[] p) => Math.Sin(p[0]) + Math.Cos(p[1]);
        var ap = new ChebyshevApproximation(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 16, 16 });
        ap.Build();

        var s = ap.SobolIndices();
        TestFixtures.AssertClose(1.0, s.FirstOrder[0] + s.FirstOrder[1], rtol: 1e-6, atol: 1e-6);
        TestFixtures.AssertClose(s.FirstOrder[0], s.TotalOrder[0], rtol: 1e-6, atol: 1e-6);
        TestFixtures.AssertClose(s.FirstOrder[1], s.TotalOrder[1], rtol: 1e-6, atol: 1e-6);
    }

    [Theory]
    [InlineData(1e-7, false)]
    [InlineData(1e-9, false)]
    [InlineData(1e-7, true)]
    [InlineData(1e-9, true)]
    public void Total_index_of_a_weak_input_is_accurate(double weight, bool knot)
    {
        // Both inputs are uniform and linear, and nothing interacts. A knot changes nothing.
        // The share of the weak input is weight^2 / (1 + weight^2).
        double F(double[] p) => p[0] + weight * p[1];
        double[][] domain = [[0.0, 1.0], [0.0, 1.0]];
        SobolResult s;
        double expected = weight * weight / (1.0 + weight * weight);
        if (knot)
        {
            var spline = new ChebyshevSpline(F, domain, new[] { 5, 5 }, new double[][] { [0.5], [] });
            spline.Build();
            s = spline.SobolIndices();
        }
        else
        {
            var dense = new ChebyshevApproximation(F, domain, new[] { 5, 5 });
            dense.Build();
            s = dense.SobolIndices();
        }

        // Node values near 1 hide relative changes of about 1e-16 / weight in the weak input.
        Assert.Equal(1.0, s.TotalOrder[1] / expected, 1e-5);
        Assert.InRange(s.TotalOrder[1], s.FirstOrder[1], 1.0);
        Assert.InRange(s.TotalOrder[0], s.FirstOrder[0], 1.0);
    }

    [Fact]
    public void Test_pure_first_dim_function()
    {
        // f(x, y) = sin(x) — constant in y.
        // FirstOrder[0] ≈ 1; FirstOrder[1] ≈ 0; TotalOrder[1] ≈ 0.
        static double F(double[] p) => Math.Sin(p[0]);
        var ap = new ChebyshevApproximation(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 16, 16 });
        ap.Build();

        var s = ap.SobolIndices();
        TestFixtures.AssertClose(1.0, s.FirstOrder[0], rtol: 1e-6, atol: 1e-6);
        TestFixtures.AssertClose(0.0, s.FirstOrder[1], rtol: 0, atol: 1e-10);
        TestFixtures.AssertClose(0.0, s.TotalOrder[1], rtol: 0, atol: 1e-10);
    }

    [Fact]
    public void Test_multiplicative_function_total_order_is_one()
    {
        // f(x, y) = x * y on [-1,1]^2 — pure interaction term, no additive part.
        // FirstOrder[*] ≈ 0; TotalOrder[0] ≈ TotalOrder[1] ≈ 1.
        static double F(double[] p) => p[0] * p[1];
        var ap = new ChebyshevApproximation(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 8, 8 });
        ap.Build();

        var s = ap.SobolIndices();
        TestFixtures.AssertClose(0.0, s.FirstOrder[0], rtol: 0, atol: 1e-10);
        TestFixtures.AssertClose(0.0, s.FirstOrder[1], rtol: 0, atol: 1e-10);
        TestFixtures.AssertClose(1.0, s.TotalOrder[0], rtol: 1e-10, atol: 1e-10);
        TestFixtures.AssertClose(1.0, s.TotalOrder[1], rtol: 1e-10, atol: 1e-10);
    }

    [Fact]
    public void Test_total_order_at_least_first_order()
    {
        // Invariant: FirstOrder[d] <= TotalOrder[d] for every d.
        static double F(double[] p) => Math.Sin(p[0] * p[1]) + Math.Cos(p[2]);
        var ap = new ChebyshevApproximation(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 12, 12, 12 });
        ap.Build();

        var s = ap.SobolIndices();
        for (int d = 0; d < 3; d++)
            Assert.True(s.FirstOrder[d] <= s.TotalOrder[d] + 1e-12,
                $"FirstOrder[{d}]={s.FirstOrder[d]} > TotalOrder[{d}]={s.TotalOrder[d]}");
    }

    [Fact]
    public void Test_dim_importance_ranking()
    {
        // f(x,y,z) = 100*sin(x) + 1*y + 0.01*z*z — clearly x > y > z by sensitivity.
        static double F(double[] p) => 100 * Math.Sin(p[0]) + p[1] + 0.01 * p[2] * p[2];
        var ap = new ChebyshevApproximation(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 12, 12, 12 });
        ap.Build();

        var s = ap.SobolIndices();
        Assert.True(s.TotalOrder[0] > s.TotalOrder[1]);
        Assert.True(s.TotalOrder[1] > s.TotalOrder[2]);
    }

    [Fact]
    public void Test_1d_function_first_order_equals_total_order_one()
    {
        // 1D function: FirstOrder[0] = TotalOrder[0] = 1 (no interaction possible).
        static double F(double[] p) => Math.Sin(p[0]);
        var ap = new ChebyshevApproximation(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 16 });
        ap.Build();

        var s = ap.SobolIndices();
        TestFixtures.AssertClose(1.0, s.FirstOrder[0], rtol: 1e-6, atol: 1e-6);
        TestFixtures.AssertClose(1.0, s.TotalOrder[0], rtol: 1e-6, atol: 1e-6);
    }

    [Fact]
    public void Test_constant_function_zero_variance()
    {
        // f(x, y) = 5 — constant. DCT-II may leave ~1e-29 noise, which is
        // below the relative floor scale * 1e-28 and therefore reports zero indices.
        static double F(double[] p) => 5.0;
        var ap = new ChebyshevApproximation(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 8, 8 });
        ap.Build();

        var s = ap.SobolIndices();
        Assert.True(s.Variance < 1e-20,
            $"Constant function should have near-zero variance, got {s.Variance}");
        Assert.Equal(0.0, s.FirstOrder[0]);
        Assert.Equal(0.0, s.TotalOrder[1]);
    }

    [Fact]
    public void Test_zero_function_zero_variance()
    {
        static double F(double[] p) => 0.0;
        var ap = new ChebyshevApproximation(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 8, 8 });
        ap.Build();

        var s = ap.SobolIndices();
        Assert.Equal(0.0, s.Variance);
        Assert.Equal(0.0, s.FirstOrder[0]);
        Assert.Equal(0.0, s.TotalOrder[1]);
    }

    [Fact]
    public void Test_large_constant_plus_tiny_signal_recovers_dim()
    {
        // A fixed absolute variance cutoff can incorrectly suppress valid
        // low-amplitude sensitivity when a large constant offset is present.
        static double F(double[] p) => 1.0 + 1e-12 * p[0];
        var ap = new ChebyshevApproximation(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 8, 8 });
        ap.Build();

        var s = ap.SobolIndices();
        Assert.True(s.Variance > 1e-25,
            $"Variance={s.Variance} should preserve the tiny nonconstant signal");
        TestFixtures.AssertClose(1.0, s.FirstOrder[0], rtol: 1e-6, atol: 1e-6);
        Assert.True(s.TotalOrder[1] < 1e-5,
            $"TotalOrder[1]={s.TotalOrder[1]} should remain at numerical noise level");
    }

    [Fact]
    public void Test_unbuilt_throws()
    {
        static double F(double[] p) => p[0];
        var ap = new ChebyshevApproximation(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 8 }, deferBuild: true);
        Assert.Throws<InvalidOperationException>(() => ap.SobolIndices());
    }
}

// ======================================================================
// TestSplineSobolIndices (Phase 6 Task 7)
// ======================================================================

public class TestSplineSobolIndices
{
    [Fact]
    public void Test_single_piece_matches_approx()
    {
        // Single-piece spline (no interior knots) matches Approx exactly.
        static double F(double[] p) => Math.Sin(p[0]) + Math.Cos(p[1]);
        var domain = new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } };
        var nNodes = new[] { 16, 16 };

        var ap = new ChebyshevApproximation(F, domain, nNodes);
        ap.Build();
        var apSob = ap.SobolIndices();

        var sp = new ChebyshevSpline(F, domain, nNodes,
            new[] { Array.Empty<double>(), Array.Empty<double>() });
        sp.Build();
        var spSob = sp.SobolIndices();

        TestFixtures.AssertClose(apSob.FirstOrder[0], spSob.FirstOrder[0], rtol: 1e-10, atol: 1e-10);
        TestFixtures.AssertClose(apSob.FirstOrder[1], spSob.FirstOrder[1], rtol: 1e-10, atol: 1e-10);
        TestFixtures.AssertClose(apSob.TotalOrder[0], spSob.TotalOrder[0], rtol: 1e-10, atol: 1e-10);
    }

    [Fact]
    public void Test_piecewise_abs_x_1d()
    {
        // f(x) = |x| on [-1,1] with knot at 0; per-piece smooth, both pieces equal volume.
        static double F(double[] p) => Math.Abs(p[0]);
        var sp = new ChebyshevSpline(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 8 },
            new[] { new[] { 0.0 } });
        sp.Build();

        var s = sp.SobolIndices();
        // 1D: FirstOrder[0] = TotalOrder[0] = 1 (or 0 if Variance is 0; |x| is non-constant so Variance > 0).
        Assert.True(s.Variance > 0);
        TestFixtures.AssertClose(1.0, s.FirstOrder[0], rtol: 1e-10, atol: 1e-10);
        TestFixtures.AssertClose(1.0, s.TotalOrder[0], rtol: 1e-10, atol: 1e-10);
    }

    [Fact]
    public void Test_piecewise_step_has_between_piece_variance()
    {
        static double F(double[] p) => p[0] < 0.0 ? 0.0 : 1.0;
        var sp = new ChebyshevSpline(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 3 },
            new[] { new[] { 0.0 } });
        sp.Build();

        var s = sp.SobolIndices();

        Assert.True(s.Variance > 0.0,
            "A step spline is nonconstant even though each constant piece has zero internal variance.");
        TestFixtures.AssertClose(1.0, s.FirstOrder[0], rtol: 1e-12, atol: 1e-12);
        TestFixtures.AssertClose(1.0, s.TotalOrder[0], rtol: 1e-12, atol: 1e-12);
    }

    [Fact]
    public void Test_piecewise_x_active_on_one_y_piece_counts_interaction()
    {
        static double F(double[] p) => p[1] < 0.0 ? p[0] : 0.0;
        var sp = new ChebyshevSpline(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 5, 3 },
            new[] { Array.Empty<double>(), new[] { 0.0 } });
        sp.Build();

        var s = sp.SobolIndices();

        Assert.True(s.Variance > 0.0);
        TestFixtures.AssertClose(0.5, s.FirstOrder[0], rtol: 1e-10, atol: 1e-10);
        TestFixtures.AssertClose(0.0, s.FirstOrder[1], rtol: 1e-10, atol: 1e-10);
        TestFixtures.AssertClose(1.0, s.TotalOrder[0], rtol: 1e-10, atol: 1e-10);
        TestFixtures.AssertClose(0.5, s.TotalOrder[1], rtol: 1e-10, atol: 1e-10);
    }

    [Fact]
    public void Test_piecewise_abs_x_plus_abs_y_2d()
    {
        // f(x,y) = |x| + |y| with knots at 0 in both dims. Additive → both first-orders sum to 1.
        static double F(double[] p) => Math.Abs(p[0]) + Math.Abs(p[1]);
        var sp = new ChebyshevSpline(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 8, 8 },
            new[] { new[] { 0.0 }, new[] { 0.0 } });
        sp.Build();

        var s = sp.SobolIndices();
        TestFixtures.AssertClose(1.0, s.FirstOrder[0] + s.FirstOrder[1], rtol: 1e-6, atol: 1e-6);
        // Both dims contribute roughly equally (symmetric function on symmetric domain).
        TestFixtures.AssertClose(s.FirstOrder[0], s.FirstOrder[1], rtol: 1e-6, atol: 1e-6);
    }

    [Fact]
    public void Test_unbuilt_throws()
    {
        static double F(double[] p) => p[0];
        var sp = new ChebyshevSpline(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 5 },
            new[] { Array.Empty<double>() });
        // sp not built — should throw.
        Assert.Throws<InvalidOperationException>(() => sp.SobolIndices());
    }
}

public class SobolIndicesTests
{
    [Fact]
    public void CoefficientsThatOverflowAreRejected()
    {
        var model = ChebyshevApproximation.FromValues([1e308, 1e308, 1e308, 1e308], [[-1, 1]], [4]);
        var error = Assert.Throws<ArgumentException>(() => model.SobolIndices());
        Assert.Contains("NaN or Inf", error.Message);
    }

    [Fact]
    public void Test_sobol_indices_throws_when_pieces_array_partially_null()
    {
        // ChebyshevSpline.SobolIndices defensive guard for partial-built state.
        // We construct via the ctor without calling Build() — Pieces are null until Build.
        static double F(double[] p) => Math.Sin(p[0]);
        var sp = new ChebyshevSpline(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 8 },
            new[] { Array.Empty<double>() });
        // Without Build(), Pieces[i].TensorValues is null.
        Assert.Throws<InvalidOperationException>(() => sp.SobolIndices());
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(1e8)]
    public void SymmetricProductHasOnlyInteractionEnergy(double offset)
    {
        var s = new ChebyshevSpline(x => offset + x[0] * x[1],
            [[-1, 1], [-1, 1]], [5, 5], [[0], [0]]);
        s.Build();
        var result = s.SobolIndices();
        // E[X²] = 1/3.
        Assert.Equal(1.0 / 9, result.Variance, tolerance: 1e-7);
        Assert.All(result.FirstOrder, v => Assert.Equal(0, v, 10));
        Assert.All(result.TotalOrder, v => Assert.Equal(1, v, 10));
    }

    [Fact]
    public void UnequalPieceLengthsWeightTheGateProbability()
    {
        // X * I(Y > 1/2) has E[f|X] = X/4 and E[f|Y] = 0.
        var s = new ChebyshevSpline(x => x[1] > 0.5 ? x[0] : 0,
            [[-1, 1], [-1, 1]], [5, 6], [[], [0.5]]);
        s.Build();
        var result = s.SobolIndices();
        Assert.Equal(0.25, result.FirstOrder[0], 12);
        Assert.Equal(0, result.FirstOrder[1], 12);
        Assert.Equal(1, result.TotalOrder[0], 12);
        Assert.Equal(0.75, result.TotalOrder[1], 12);
    }

    [Theory]
    [InlineData("dense")]
    [InlineData("spline")]
    [InlineData("tt")]
    public void ProbabilityVarianceOnRectangularDomain(string kind)
    {
        // A uniform input has variance width²/12, and an arcsine input has width²/8.
        var indices = Model(kind, x => x[0] + 2 * x[1], [[1, 5], [-2, 4]], [6, 6], [[], []]);
        static InputDistribution Arcsine(double lo, double width) => new(
            x => 2 / Math.PI * Math.Asin(Math.Sqrt((x - lo) / width)),
            p => lo + width * Math.Pow(Math.Sin(Math.PI * p / 2), 2));
        AssertIndices([0.1, 0.9], [0.1, 0.9], 40.0 / 3, indices([null, null]));
        AssertIndices([0.1, 0.9], [0.1, 0.9], 20, indices([Arcsine(1, 4), Arcsine(-2, 6)]));
    }

    [Theory]
    [InlineData(3.7)]
    [InlineData(0.1)]
    [InlineData(-1234.5678)]
    [InlineData(1e6 + 0.3)]
    [InlineData(1.0 / 3.0)]
    public void SobolIndices_constant_spline_reports_zero_variance(double constant)
    {
        var spline = new ChebyshevSpline(
            _ => constant,
            new[] { new[] { 0.0, 1.0 }, new[] { -2.0, 5.0 } },
            new[] { 7, 9 },
            new[] { new[] { 0.3, 0.7 }, new[] { 0.1, 1.9, 3.3 } });
        spline.Build();

        var result = spline.SobolIndices();

        Assert.Equal(0.0, result.Variance);
        Assert.All(result.FirstOrder, s => Assert.Equal(0.0, s));
        Assert.All(result.TotalOrder, s => Assert.Equal(0.0, s));
    }

    [Fact]
    public void SobolIndices_small_signal_on_large_offset_is_not_lost()
    {
        // Only x[0] matters; the signal is ~1e-9 of the offset.
        var spline = new ChebyshevSpline(
            x => 1e6 + 1e-3 * x[0],
            new[] { new[] { 0.0, 1.0 }, new[] { 0.0, 1.0 } },
            new[] { 5, 5 },
            new[] { new[] { 0.5 }, new[] { 0.4 } });
        spline.Build();

        var result = spline.SobolIndices();

        Assert.True(result.Variance > 0.0);
        Assert.Equal(1.0, result.FirstOrder[0], 3);
        Assert.Equal(0.0, result.FirstOrder[1], 3);
        Assert.Equal(1.0, result.TotalOrder[0], 3);
        Assert.Equal(0.0, result.TotalOrder[1], 3);
    }

    // ------------------------------------------------------------------
    // Input distributions
    // ------------------------------------------------------------------

    private static Func<IReadOnlyList<InputDistribution?>, SobolResult> Model(
        string kind, Func<double[], double> f, double[][] domain, int[] nodes, double[][] knots)
    {
        if (kind == "dense")
        {
            var dense = new ChebyshevApproximation(f, domain, nodes);
            dense.Build();
            return dense.SobolIndices;
        }
        if (kind == "spline")
        {
            var spline = new ChebyshevSpline(f, domain, nodes, knots);
            spline.Build();
            return spline.SobolIndices;
        }
        var tt = new ChebyshevTT(f, domain, nodes);
        tt.Build(method: "svd");
        // A cycle, so that confusing a permutation with its inverse shows.
        return kind == "reordered"
            ? tt.Reorder(domain.Length == 2 ? [1, 0] : [1, 2, 0]).SobolIndices
            : tt.SobolIndices;
    }

    private static void AssertIndices(
        double[] first, double[] total, double variance, SobolResult actual, double tolerance = 1e-9)
    {
        Assert.Equal(1.0, actual.Variance / variance, tolerance);
        for (int d = 0; d < first.Length; d++)
        {
            Assert.Equal(first[d], actual.FirstOrder[d], tolerance);
            Assert.Equal(total[d], actual.TotalOrder[d], tolerance);
        }
    }

    private static InputDistribution Of(Normal law) => new(law.CumulativeDistribution, law.InverseCumulativeDistribution);

    private static InputDistribution Uniform(double lo, double hi)
    {
        var law = new ContinuousUniform(lo, hi);
        return new(law.CumulativeDistribution, law.InverseCumulativeDistribution);
    }

    [Theory]
    [InlineData("dense")]
    [InlineData("spline")]
    [InlineData("tt")]
    [InlineData("reordered")]
    public void IshigamiMatchesItsClosedForm(string kind)
    {
        var indices = Model(kind,
            x => (1 + 0.1 * Math.Pow(x[2], 4)) * Math.Sin(x[0]) + 7 * Math.Pow(Math.Sin(x[1]), 2),
            [[-Math.PI, Math.PI], [-Math.PI, Math.PI], [-Math.PI, Math.PI]], [20, 26, 5], [[0.5], [], [-1]]);
        double first = Math.Pow(1 + Math.Pow(Math.PI, 4) / 50, 2) / 2;
        double second = 49.0 / 8;
        double both = 0.01 * Math.Pow(Math.PI, 8) * (1.0 / 18 - 1.0 / 50);
        double variance = first + second + both;
        AssertIndices(
            [first / variance, second / variance, 0],
            [(first + both) / variance, second / variance, both / variance],
            variance, indices([null, null, null]), 1e-7);
    }

    public static TheoryData<double[][]> KnotLayouts => new(
        [[], []], [[0], []], [[], [0]], [[0.3], [-0.5, 0.2]]);

    [Theory]
    [MemberData(nameof(KnotLayouts))]
    public void KnotsDoNotChangeTheRanking(double[][] knots)
    {
        // Under the arcsine law of 0.16.0 a knot at zero in the first input made the second rank first.
        var indices = Model("spline",
            x => x[0] + 1.05 * (0.3 * x[1] + 0.7 * Math.Pow(x[1], 3)), [[-1, 1], [-1, 1]], [5, 5], knots);
        double second = 1.05 * 1.05 * (0.3 * 0.3 / 3 + 2 * 0.3 * 0.7 / 5 + 0.7 * 0.7 / 7);
        double share = 1 / (1 + 3 * second);
        AssertIndices([share, 1 - share], [share, 1 - share], 1.0 / 3 + second, indices([null, null]));
    }

    [Theory]
    [InlineData("dense", 8)]
    [InlineData("dense", 40)]
    [InlineData("spline", 8)]
    [InlineData("spline", 40)]
    [InlineData("reordered", 8)]
    [InlineData("reordered", 40)]
    public void NormalInputsDoNotDependOnTheBox(string kind, double width)
    {
        // The energies of XY are E[Y]²Var(X), E[X]²Var(Y) and Var(X)Var(Y).
        var indices = Model(kind, x => x[0] * x[1],
            [[1 - width * 0.2, 1 + width * 0.2], [2 - width * 0.3, 2 + width * 0.3]], [5, 4], [[1.1], []]);
        double a = 0.4 * 0.4, b = 0.3 * 0.3, c = 0.06 * 0.06, variance = a + b + c;
        AssertIndices([a / variance, b / variance], [(a + c) / variance, (b + c) / variance],
            variance, indices([Of(new Normal(1, 0.2)), Of(new Normal(2, 0.3))]));
    }

    [Theory]
    [InlineData("dense")]
    [InlineData("tt")]
    [InlineData("reordered")]
    public void EachDistributionBelongsToItsOwnInput(string kind)
    {
        var indices = Model(kind, x => x[0] + 2 * x[1] + 3 * x[2],
            [[0.2, 1.8], [0.4, 3.6], [0.6, 5.4]], [3, 4, 5], [[], [], []]);
        double[] share = [0.01 / 0.98, 0.16 / 0.98, 0.81 / 0.98];
        AssertIndices(share, share, 0.98,
            indices([Of(new Normal(1, 0.1)), Of(new Normal(2, 0.2)), Of(new Normal(3, 0.3))]));
    }

    [Fact]
    public void PiecesWithDifferentDegreesAreAveragedTogether()
    {
        // X on [0, 1/2] and X² on [1/2, 1], times 1 + Y, with 3 to 6 nodes per piece.
        var spline = new ChebyshevSpline(x => (x[0] < 0.5 ? x[0] : x[0] * x[0]) * (1 + x[1]),
            [[0, 1], [0, 1]], [[3, 5], [4, 6]], [[0.5], [0.25]]);
        spline.Build();
        double mean = 1.0 / 8 + 7.0 / 24, square = 1.0 / 24 + 31.0 / 160;
        double x = square - mean * mean, y = 1.0 / 12, yMean = 1.5;
        double a = x * yMean * yMean, b = mean * mean * y, c = x * y, variance = a + b + c;
        AssertIndices([a / variance, b / variance], [(a + c) / variance, (b + c) / variance],
            variance, spline.SobolIndices());
    }

    [Theory]
    [InlineData("dense", 0)]
    [InlineData("dense", 10)]
    [InlineData("spline", 10)]
    [InlineData("tt", 10)]
    public void DistributionIsConditionedOnTheDomain(string kind, double start)
    {
        // An exponential has no memory: every interval of length 1 has the same conditional law,
        // with first two moments 1 - q/(1 - q) and 2 - 3q/(1 - q) from its start, q = exp(-1).
        var law = new Exponential(1);
        var indices = Model(kind, x => x[0] + x[1], [[start, start + 1], [0, 1]], [4, 4], [[start + 0.5], []]);
        double odds = Math.Exp(-1) / (1 - Math.Exp(-1));
        double tail = 2 - 3 * odds - (1 - odds) * (1 - odds), variance = tail + 1.0 / 12;
        AssertIndices([tail / variance, 1 - tail / variance], [tail / variance, 1 - tail / variance], variance,
            indices([new(law.CumulativeDistribution, law.InverseCumulativeDistribution), null]));
    }

    [Theory]
    [InlineData("dense")]
    [InlineData("spline")]
    [InlineData("tt")]
    public void DomainFarInTheUpperTailNeedsTheConditionalDistribution(string kind)
    {
        // A standard normal on [8, 9]: its Cdf rounds to 1 within a few units.
        var indices = Model(kind, x => x[0], [[8, 9]], [4], [[8.2]]);
        var error = Assert.Throws<ArgumentException>(() => indices([Of(new Normal())]));
        Assert.Contains("given that it lies in the domain", error.Message);

        static double Above(double x) => SpecialFunctions.Erfc(x / Math.Sqrt(2)) / 2;
        static double Density(double x) => Math.Exp(-x * x / 2) / Math.Sqrt(2 * Math.PI);
        double inDomain = Above(8) - Above(9);
        var given = new InputDistribution(
            x => (Above(8) - Above(x)) / inDomain,
            p => Math.Sqrt(2) * SpecialFunctions.ErfcInv(2 * (Above(8) - p * inDomain)));
        // Variance of a truncated normal.
        double mean = (Density(8) - Density(9)) / inDomain;
        double variance = 1 + (8 * Density(8) - 9 * Density(9)) / inDomain - mean * mean;
        AssertIndices([1], [1], variance, indices([given]), 1e-8);
    }

    [Fact]
    public void PiecesWithoutProbabilityAreIgnored()
    {
        var indices = Model("spline", x => x[0] > 0.5 ? x[0] + x[1] : 1e200 * (1 + x[1]),
            [[0, 1], [0, 1]], [4, 4], [[0.5], []]);
        AssertIndices([0.09 / 1.09, 1 / 1.09], [0.09 / 1.09, 1 / 1.09], 1.09 / 12, indices([Uniform(0.6, 0.9), null]));
    }

    [Theory]
    [InlineData("dense")]
    [InlineData("spline")]
    [InlineData("tt")]
    public void HugeValuesAreNotMistakenForAConstant(string kind)
    {
        SobolResult Indices(Func<double[], double> f) =>
            Model(kind, f, [[-1, 1], [-1, 1]], [4, 4], [[0], []])([null, null]);
        // The square of the mean overflows, and the variance does not.
        AssertIndices([0.2, 0.8], [0.2, 0.8], 5e306 / 3, Indices(x => 1e153 * (100 + x[0] + 2 * x[1])));
        var error = Assert.Throws<ArgumentException>(() => Indices(x => 1e160 * (x[0] + 2 * x[1])));
        Assert.Contains("Variance must be finite", error.Message);
    }

    [Theory]
    [InlineData("dense")]
    [InlineData("spline")]
    [InlineData("tt")]
    public void UnusableDistributionsAreRejected(string kind)
    {
        var indices = Model(kind, x => x[0] + x[1], [[-1, 1], [-1, 1]], [4, 4], [[], []]);
        Assert.Throws<ArgumentNullException>(() => indices(null!));
        var count = Assert.Throws<ArgumentException>(() => indices([null]));
        Assert.Contains("distributions has 1 entries, expected 2", count.Message);
        var outside = Assert.Throws<ArgumentException>(() => indices([null, Uniform(5, 6)]));
        Assert.Contains("distributions[1] has no probability in [-1, 1]", outside.Message);
    }
}
