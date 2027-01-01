using ChebyshevSharp.Internal;
using ChebyshevSharp.Tests.Helpers;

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
        // Both inputs are linear, so each variance is weight^2 / 8 and nothing interacts.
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
            // Splitting the first axis changes its variance from 1/8 to 1/32 + 1/16.
            expected = weight * weight / 8.0 / (3.0 / 32.0 + weight * weight / 8.0);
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
    public void Test_compute_sobol_rejects_nan_coefficients()
    {
        // Direct internal call exercises the NaN/Inf guard at Sensitivity.cs:88-91.
        var coeffs = new double[] { 1.0, 2.0, double.NaN, 4.0 };
        var ex = Assert.Throws<ArgumentException>(
            () => Sensitivity.ComputeSobolFromCoeffs(coeffs, new[] { 4 }));
        Assert.Contains("NaN or Inf", ex.Message);
    }

    [Fact]
    public void Test_compute_sobol_rejects_inf_coefficients()
    {
        var coeffs = new double[] { 1.0, double.PositiveInfinity, 3.0, 4.0 };
        var ex = Assert.Throws<ArgumentException>(
            () => Sensitivity.ComputeSobolFromCoeffs(coeffs, new[] { 4 }));
        Assert.Contains("NaN or Inf", ex.Message);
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
        // E[X|interval] = ±1/2, Var[X|interval] = 1/8, so E[X²] = 3/8.
        Assert.Equal(9.0 / 64, result.Variance, tolerance: 1e-7);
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
        // X=3+2cos(U), Y=1+3cos(V) for independent uniform angles on [0,pi].
        // Var(X+2Y) = 4/2 + 36/2.
        static double F(double[] x) => x[0] + 2 * x[1];
        double[][] domain = [[1, 5], [-2, 4]];
        int[] nodes = [6, 6];
        SobolResult result;
        if (kind == "dense")
        {
            var dense = new ChebyshevApproximation(F, domain, nodes);
            dense.Build();
            result = dense.SobolIndices();
        }
        else if (kind == "spline")
        {
            var spline = new ChebyshevSpline(F, domain, nodes, [[], []]);
            spline.Build();
            result = spline.SobolIndices();
        }
        else
        {
            var tt = new ChebyshevTT(x => F(x), domain, nodes);
            tt.Build(method: "svd");
            result = tt.SobolIndices();
        }
        Assert.Equal(20, result.Variance, 10);
        Assert.Equal(0.1, result.FirstOrder[0], 10);
        Assert.Equal(0.9, result.FirstOrder[1], 10);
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
}
