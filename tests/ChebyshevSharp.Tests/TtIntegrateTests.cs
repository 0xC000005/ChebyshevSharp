using ChebyshevSharp;
using System.Collections.Generic;
using System;
using Xunit;
using ChebyshevSharp.Tests.Helpers;

namespace ChebyshevSharp.Tests;

// ======================================================================
// TestTtFullIntegrate (Phase 5)
// ======================================================================

public class TestTtFullIntegrate
{
    [Fact]
    public void Test_separable_function_sin_times_cos()
    {
        // f(x, y) = sin(x) * cos(y) over [-1, 1]^2.
        // ∫∫ = (∫sin) (∫cos) = 0 * (2 sin 1) = 0.
        static double F(double[] x) => Math.Sin(x[0]) * Math.Cos(x[1]);
        var tt = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 12, 12 });
        tt.Build(seed: 42);
        var result = tt.Integrate();
        TestFixtures.AssertClose(0.0, result, rtol: 1e-8, atol: 1e-8);
    }

    [Fact]
    public void Test_constant_function_volume()
    {
        // f = 7 over [0, 2] x [0, 3] integrates to 7 * 6 = 42.
        static double F(double[] x) => 7.0;
        var tt = new ChebyshevTT(F,
            new[] { new[] { 0.0, 2.0 }, new[] { 0.0, 3.0 } },
            new[] { 4, 4 });
        tt.Build(seed: 42);
        var result = tt.Integrate();
        TestFixtures.AssertClose(42.0, result, rtol: 1e-10, atol: 1e-10);
    }

    [Fact]
    public void Test_5d_separable_against_analytical()
    {
        // f(x) = exp(-Σ x_i^2) over [-1, 1]^5.
        // ∫_{-1}^{1} exp(-x^2) dx = sqrt(pi) * erf(1) ≈ 1.49364826562485.
        // Total = (sqrt(pi) * erf(1))^5.
        static double F(double[] x)
        {
            double s = 0;
            for (int i = 0; i < x.Length; i++) s += x[i] * x[i];
            return Math.Exp(-s);
        }
        var domain = new[] {
            new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 },
            new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }
        };
        var tt = new ChebyshevTT(F, domain, new[] { 10, 10, 10, 10, 10 });
        tt.Build(seed: 42);
        double cheb = tt.Integrate();
        // sqrt(pi) * erf(1)
        double oneD = Math.Sqrt(Math.PI) * Erf(1.0);
        double expected = Math.Pow(oneD, 5);
        TestFixtures.AssertClose(expected, cheb, rtol: 1e-4, atol: 1e-4);
    }

    [Fact]
    public void Test_works_after_method_svd()
    {
        // f(x, y) = x * y; ∫∫ = 0 over [-1, 1]^2.
        static double F(double[] x) => x[0] * x[1];
        var tt = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 6, 6 });
        tt.Build(method: "svd");
        var result = tt.Integrate();
        TestFixtures.AssertClose(0.0, result, rtol: 1e-10, atol: 1e-10);
    }

    [Fact]
    public void Test_dims_order_invariance()
    {
        // IntegrateOut(0, 1) should equal IntegrateOut(1, 0).
        static double F(double[] x) => Math.Sin(x[0]) + Math.Cos(x[1]) + x[2];
        var ttA = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 10, 10, 10 });
        ttA.Build(seed: 42);
        double a = ttA.IntegrateOut(0, 1).Eval([0.3]);

        var ttB = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 10, 10, 10 });
        ttB.Build(seed: 42);
        double b = ttB.IntegrateOut(1, 0).Eval([0.3]);
        TestFixtures.AssertClose(a, b, rtol: 1e-10, atol: 1e-10);
    }

    // Abramowitz & Stegun 7.1.26 erf approximation (sufficient for 1e-4 tolerance).
    private static double Erf(double x)
    {
        double sign = x < 0 ? -1 : 1;
        double absX = Math.Abs(x);
        double t = 1.0 / (1.0 + 0.3275911 * absX);
        double y = 1.0 - (((((1.061405429 * t - 1.453152027) * t)
            + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
            * Math.Exp(-absX * absX);
        return sign * y;
    }
}

// ======================================================================
// TestTtPartialIntegrate (Phase 5)
// ======================================================================

public class TestTtPartialIntegrate
{
    [Fact]
    public void Test_returns_tt_with_correct_shape()
    {
        static double F(double[] x) => x[0] + x[1] + x[2];
        var tt = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 6, 6, 6 });
        tt.Build(seed: 42);
        var result = tt.IntegrateOut(1);
        Assert.IsType<ChebyshevTT>(result);
        var resultTt = (ChebyshevTT)result;
        Assert.Equal(2, resultTt.NumDimensions);
        Assert.Equal(new[] { 6, 6 }, resultTt.NNodes);
    }

    [Fact]
    public void Test_endpoint_dim_left()
    {
        // Integrate over dim 0 (no left neighbor). f(x, y) = x * y.
        // ∫_{-1}^{1} x dx = 0, so result(y) ≈ 0 for all y.
        static double F(double[] x) => x[0] * x[1];
        var tt = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 4, 6 });
        tt.Build(seed: 42);
        var result = tt.IntegrateOut(0);
        TestFixtures.AssertClose(0.0, result.Eval(new[] { 0.5 }), rtol: 1e-10, atol: 1e-10);
    }

    [Fact]
    public void Test_endpoint_dim_right()
    {
        // Integrate over last dim (no right neighbor). f(x, y) = x * y.
        // ∫_{-1}^{1} y dy = 0, so result(x) ≈ 0.
        static double F(double[] x) => x[0] * x[1];
        var tt = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 6, 4 });
        tt.Build(seed: 42);
        var result = tt.IntegrateOut(1);
        TestFixtures.AssertClose(0.0, result.Eval(new[] { 0.5 }), rtol: 1e-10, atol: 1e-10);
    }

    [Fact]
    public void Test_partial_consistent_with_consecutive()
    {
        // integrate([0, 1]) on a 3D TT should equal integrate([1]).integrate([0]).
        // Note: after integrate([1]) returns a 2D TT over (orig_dim_0, orig_dim_2),
        // its "dim 0" is original dim 0 — so chained integrate([0]) is correct.
        static double F(double[] x) => Math.Sin(x[0]) * Math.Cos(x[1]) * (1 + x[2] * x[2]);
        var ttA = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 10, 10, 10 });
        ttA.Build(seed: 42);
        var ttB = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 10, 10, 10 });
        ttB.Build(seed: 42);

        var joint = ttA.IntegrateOut(0, 1);
        var step1 = ttB.IntegrateOut(1);
        var step2 = step1.IntegrateOut(0);

        double xTest = 0.3;
        TestFixtures.AssertClose(
            joint.Eval(new[] { xTest }),
            step2.Eval(new[] { xTest }),
            rtol: 1e-8, atol: 1e-8);
    }

    [Fact]
    public void Test_with_sub_interval_bounds()
    {
        // ∫_0^1 x dx = 0.5 over [-1, 1].
        static double F(double[] x) => x[0];
        var tt = new ChebyshevTT(F, new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        tt.Build(seed: 42);
        var result = tt.Integrate(new[] { (0.0, 1.0) });
        TestFixtures.AssertClose(0.5, result, rtol: 1e-10, atol: 1e-10);
    }

    [Fact]
    public void Test_sub_interval_bounds_away_from_zero()
    {
        // ∫_3^4 x^2 y dx at y = 2 is 74/3.
        var tt = new ChebyshevTT(x => x[0] * x[0] * x[1], [[2, 5], [1, 3]], [5, 4]);
        tt.Build(seed: 42);
        var result = tt.IntegrateOut((0, 3.0, 4.0));
        Assert.Equal(74.0 / 3.0, result.Eval([2.0]), tolerance: 1e-9);
    }

    [Fact]
    public void IntegratingOutNothingGivesAnIndependentModel()
    {
        var tt = new ChebyshevTT(x => x[0] + x[1], [[-1, 1], [-1, 1]], [3, 3]);
        tt.Build();
        double before = tt.Eval([0.5, 0.25]);
        var result = tt.IntegrateOut(Array.Empty<int>());
        result.ScalarMulInPlace(3);
        Assert.Equal(before, tt.Eval([0.5, 0.25]));
        Assert.Equal(2.25, result.Eval([0.5, 0.25]), 12);
    }

    [Fact]
    public void Test_partial_eval_works_recursively()
    {
        // Result of partial integrate must be a fully-functional TT:
        // Eval, EvalBatch, and recursive Integrate all work.
        static double F(double[] x) => x[0] * x[1] + x[0];
        var tt = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 6, 6 });
        tt.Build(seed: 42);
        // ∫_{-1}^{1} (x*y + x) dx = 0 + 0 = 0 → result(y) = 0 for all y.
        var result = tt.IntegrateOut(0);
        TestFixtures.AssertClose(0.0, result.Eval(new[] { 0.5 }), rtol: 1e-10, atol: 1e-10);
        // Recursive integrate over the surviving 1D TT yields ∫_{-1}^{1} 0 dy = 0.
        double recursiveScalar = result.Integrate();
        TestFixtures.AssertClose(0.0, recursiveScalar, rtol: 1e-10, atol: 1e-10);
    }
}

// ======================================================================
// TestTtIntegrateValidation (Phase 5)
// ======================================================================

public class TestTtIntegrateValidation
{
    private static ChebyshevTT Make2D()
    {
        static double F(double[] x) => x[0];
        var tt = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 4, 4 });
        tt.Build(seed: 42);
        return tt;
    }

    [Fact]
    public void Test_unbuilt_tt_raises()
    {
        static double F(double[] x) => x[0];
        var tt = new ChebyshevTT(F, new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        // Don't build.
        Assert.Throws<InvalidOperationException>(() => tt.Integrate());
    }

    [Fact]
    public void Test_dims_out_of_range_raises()
    {
        var tt = Make2D();
        var ex = Assert.Throws<ArgumentException>(() => tt.IntegrateOut(5));
        Assert.Contains("out-of-range", ex.Message);
    }

    [Fact]
    public void Test_bounds_outside_domain_raises()
    {
        static double F(double[] x) => x[0];
        var tt = new ChebyshevTT(F, new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        tt.Build(seed: 42);
        Assert.Throws<ArgumentException>(() =>
            tt.Integrate(new[] { (-2.0, 2.0) }));
    }

    [Fact]
    public void Test_bounds_length_mismatch_raises()
    {
        var tt = Make2D();
        Assert.Throws<ArgumentException>(() =>
            tt.Integrate(new[] { (0.0, 1.0) })); // 1 pair of bounds, 2 dims
    }
}

// ======================================================================
// TestTtIntegrateCrossClass (Phase 5)
// ======================================================================

public class TestTtIntegrateCrossClass
{
    [Fact]
    public void Test_build_mode_preserved_cross()
    {
        // Partial-integrate result should preserve build mode (D3).
        static double F(double[] x) => x[0] * x[1];
        var tt = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 6, 6 });
        tt.Build(method: "cross", seed: 42);
        Assert.Equal("cross", tt.GetConstructorType());
        var result = tt.IntegrateOut(0);
        Assert.Equal("cross", result.GetConstructorType());
    }

    [Fact]
    public void Test_build_mode_preserved_svd()
    {
        static double F(double[] x) => x[0] * x[1];
        var tt = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 6, 6 });
        tt.Build(method: "svd");
        Assert.Equal("svd", tt.GetConstructorType());
        var result = tt.IntegrateOut(0);
        Assert.Equal("svd", result.GetConstructorType());
    }

    [Fact]
    public void Test_unit_volume_across_all_four_classes()
    {
        // Constant 1 over [0, 2] x [0, 3] integrates to 6 on every class.
        const double expected = 6.0;
        var domain = new[] { new[] { 0.0, 2.0 }, new[] { 0.0, 3.0 } };

        // ChebyshevApproximation
        var cheb = new ChebyshevApproximation(
            x => 1.0, domain, new[] { 4, 4 });
        cheb.Build();
        TestFixtures.AssertClose(expected, cheb.Integrate(),
            rtol: 1e-10, atol: 1e-10);

        // ChebyshevSpline (no knots — single piece behaves like Approximation)
        var spline = new ChebyshevSpline(
            x => 1.0, domain, new[] { 4, 4 },
            new[] { Array.Empty<double>(), Array.Empty<double>() });
        spline.Build();
        TestFixtures.AssertClose(expected, spline.Integrate(),
            rtol: 1e-10, atol: 1e-10);

        // ChebyshevSlider
        var slider = new ChebyshevSlider(
            x => 1.0, domain, new[] { 4, 4 },
            new[] { new[] { 0 }, new[] { 1 } },
            new[] { 1.0, 1.5 });
        slider.Build();
        TestFixtures.AssertClose(expected, slider.Integrate(),
            rtol: 1e-10, atol: 1e-10);

        // ChebyshevTT
        var tt = new ChebyshevTT(x => 1.0, domain, new[] { 4, 4 });
        tt.Build(seed: 42);
        TestFixtures.AssertClose(expected, tt.Integrate(),
            rtol: 1e-10, atol: 1e-10);
    }
}

public class TtIntegrateTests
{
    [Fact]
    public void Test_integrate_reversed_bounds_throws_user_frame_dim()
    {
        // bd.lo > bd.hi must throw with user-frame dim index. Exercises line 753.
        Func<double[], double> f = (p) => p[0] + p[1];
        var tt = new ChebyshevTT(f,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 6, 6 }, maxRank: 4, tolerance: 1e-10);
        tt.Build(seed: 42);

        var ex = Assert.Throws<ArgumentException>(() =>
            tt.IntegrateOut((0, 0.5, -0.5)));
        // The lo > hi check triggers first; message must mention "dim 0" or "lo=" or "hi="
        Assert.Contains("dim 0", ex.Message);
    }

    [Fact]
    public void Test_integrate_bounds_length_mismatch_throws()
    {
        // One pair of bounds per dimension is needed; it must throw before reaching domain validation.
        Func<double[], double> f = (p) => p[0] + p[1] + p[2];
        var tt = new ChebyshevTT(f,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 6, 6, 6 }, maxRank: 4, tolerance: 1e-10);
        tt.Build(seed: 42);

        // 3 dims, 1 bound — should throw.
        var ex = Assert.Throws<ArgumentException>(() =>
            tt.Integrate(new[] { (-0.5, 0.5) }));
        Assert.Contains("bounds length", ex.Message);
    }
}
