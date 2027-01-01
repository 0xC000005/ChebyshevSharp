using System.Collections.Generic;
using System;
using Xunit;
using ChebyshevSharp;
using ChebyshevSharp.Internal;
using ChebyshevSharp.Tests.Helpers;

namespace ChebyshevSharp.Tests;

// Port of ref/PyChebyshev/tests/test_v018_tt_parity.py classes
// TestTTAddition + TestTTScalarMul + TestTTCrossFeatures (PyChebyshev v0.18.0).
// Tests added incrementally across Phase 2 Tasks 9 and 10.
public class TtAlgebraTests
{

    [Fact]
    public void Test_tt_inner_product_self_returns_positive()
    {
        Func<double[], double> f = (p) => p[0] + p[1];
        var tt = new ChebyshevTT(f, new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 6, 6 }, maxRank: 4, tolerance: 1e-10);
        tt.Build(seed: 42);
        double ip = tt.InnerProduct(tt);
        Assert.True(ip > 0);
    }

    [Fact]
    public void Domain_comparison_is_symmetric_at_roundoff_scale()
    {
        double[] a = [50, 150], b = [50, Math.BitIncrement(150)];
        Assert.True(Internal.Algebra.SameInterval(a, b));
        Assert.True(Internal.Algebra.SameInterval(b, a));
    }

    [Fact]
    public void Domain_comparison_rejects_disjoint_small_and_large_intervals()
    {
        Assert.False(Internal.Algebra.SameInterval([0, 1e-12], [2e-12, 3e-12]));
        Assert.False(Internal.Algebra.SameInterval([1e9, 1e9 + 1], [1e9 + 2, 1e9 + 3]));
    }

    [Fact]
    public void Domain_comparison_rejects_near_misses()
    {
        Assert.False(Internal.Algebra.SameInterval([100, 101], [100.00000005, 101]));
        Assert.False(Internal.Algebra.SameInterval([1e6, 1e6 + 1e-8], [1e6 + 1e-9, 1e6 + 1.1e-8]));
    }

    private static ChebyshevTT Model(int rank)
    {
        var t = new ChebyshevTT(p => p.Sum(), [[-1, 1], [-1, 1]], [5, 5],
            maxRank: rank, maxDerivativeOrder: 1);
        t.Build(method: "svd");
        return t.Reorder([1, 0]);
    }

    [Fact]
    public void BinaryOperationsKeepLargerRankBudget()
    {
        var a = Model(2);
        var b = Model(5);
        Assert.Equal(5, (a + b).MaxRank);
        Assert.Equal(5, (a - b).MaxRank);
        a.AddInPlace(b);
        Assert.Equal(5, a.MaxRank);
        var c = Model(2);
        c.SubInPlace(b);
        Assert.Equal(5, c.MaxRank);
    }

    [Theory]
    [InlineData("dense")]
    [InlineData("spline")]
    [InlineData("slider")]
    [InlineData("tt")]
    public void DomainArithmeticAcceptsRoundingOnly(string kind)
    {
        void Add(double hi)
        {
            double[][] D(double end) => [[100, end], [0, 1]];
            static double F(double[] x) => x.Sum();
            int[] nodes = [4, 4];
            switch (kind)
            {
                case "dense":
                    ChebyshevApproximation A(double end) => new(F, D(end), nodes);
                    var a = A(200); var b = A(hi); a.Build(); b.Build(); _ = a + b;
                    break;
                case "spline":
                    ChebyshevSpline S(double end) => new(F, D(end), nodes, [[], []]);
                    var s = S(200); var t = S(hi); s.Build(); t.Build(); _ = s + t;
                    break;
                case "slider":
                    ChebyshevSlider L(double end) => new(F, D(end), nodes, [[0], [1]], [150, 0.5]);
                    var l = L(200); var m = L(hi); l.Build(); m.Build(); _ = l + m;
                    break;
                default:
                    ChebyshevTT T(double end) => new(x => x.Sum(), D(end), nodes);
                    var u = T(200); var v = T(hi); u.Build(0); v.Build(0);
                    _ = u + v;
                    _ = u.InnerProduct(v);
                    break;
            }
        }
        Add(Math.BitIncrement(200));
        var ex = Record.Exception(() => Add(200.001));
        Assert.NotNull(ex);
        Assert.Contains("domain", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Theory]
    [InlineData(1e-100)]
    [InlineData(1e-18)]
    [InlineData(1e-16)]
    [InlineData(1.0)]
    [InlineData(1e160)]
    public void TensorAlgebraPreservesScaledInteraction(double scale)
    {
        var t = new ChebyshevTT(p => 1 + p[0] * p[1], [[-1, 1], [-1, 1]], [6, 6], maxRank: 4);
        t.Build(method: "svd");
        t.ScalarMulInPlace(scale);
        double Normalized(ChebyshevTT train) => train.Eval([0.5, -0.5]) / scale;

        Assert.Equal(0.75, Normalized(t), tolerance: 1e-12);
        var rounded = t.Clone();
        rounded.RoundInPlace(1e-12);
        Assert.Equal(0.75, Normalized(rounded), tolerance: 1e-12);
        Assert.Equal(0.75, Normalized(t.Reorder([1, 0])), tolerance: 1e-12);
        Assert.Equal(1.5, Normalized(t + t), tolerance: 1e-12);
    }
}

public class BinaryAlgebraTests
{
    [Fact]
    public void Test_add_two_tts_returns_tt()
    {
        var ttF = TestFixtures.TtAlgebraF;
        var ttG = TestFixtures.TtAlgebraG;
        var result = ttF + ttG;
        Assert.IsType<ChebyshevTT>(result);
    }

    [Fact]
    public void Test_add_eval_matches_sum_of_evals()
    {
        var ttF = TestFixtures.TtAlgebraF;
        var ttG = TestFixtures.TtAlgebraG;
        var result = ttF + ttG;
        foreach (double[] p in new[] { new[] { 0.3, 0.4 }, new[] { -0.2, 0.5 }, new[] { 0.0, 0.0 } })
            TestFixtures.AssertClose(ttF.Eval(p) + ttG.Eval(p), result.Eval(p), atol: 1e-6);
    }

    [Fact]
    public void Test_subtract_returns_tt()
    {
        var ttA = TestFixtures.TtAlgebraF;
        var ttB = TestFixtures.TtAlgebraF;
        var result = ttA - ttB;
        TestFixtures.AssertClose(0.0, result.Eval(new[] { 0.3, 0.4 }), atol: 1e-6);
    }

    [Fact]
    public void Test_add_incompatible_domain_raises()
    {
        var ttF = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        var ttG = new ChebyshevTT(p => p[0], new[] { new[] { 0.0, 2.0 } }, new[] { 4 });
        ttF.Build();
        ttG.Build();
        Assert.Throws<ArgumentException>(() => { var _ = ttF + ttG; });
    }

    [Fact]
    public void Test_add_incompatible_n_nodes_raises()
    {
        var ttF = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        var ttG = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 6 });
        ttF.Build();
        ttG.Build();
        Assert.Throws<ArgumentException>(() => { var _ = ttF + ttG; });
    }

    [Fact]
    public void Test_add_function_is_null_on_result()
    {
        var ttA = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        var ttB = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        ttA.Build();
        ttB.Build();
        var result = ttA + ttB;
        Assert.Throws<InvalidOperationException>((Action)(() => result.Build()));
    }

    [Fact]
    public void Test_chained_adds_respect_max_rank()
    {
        ChebyshevTT MakeTt(double coef)
        {
            var tt = new ChebyshevTT(p => coef * (p[0] + p[1]),
                new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
                new[] { 6, 6 }, maxRank: 4);
            tt.Build();
            return tt;
        }
        var result = MakeTt(1.0) + MakeTt(2.0) + MakeTt(3.0);
        foreach (int r in result.TtRanks)
            Assert.True(r <= 4, $"max_rank=4 violated; got rank {r}");
    }

    [Fact]
    public void Test_linearity_eval()
    {
        var ttF = TestFixtures.TtAlgebraF;
        var ttG = TestFixtures.TtAlgebraG;
        // (a*f + b*g).eval(x) ≈ a*f(x) + b*g(x)
        double a = 2.0, b = -1.5;
        var combo = a * ttF + b * ttG;
        foreach (double[] p in new[] { new[] { 0.1, 0.2 }, new[] { -0.3, 0.5 } })
        {
            double expected = a * ttF.Eval(p) + b * ttG.Eval(p);
            TestFixtures.AssertClose(expected, combo.Eval(p), atol: 1e-6);
        }
    }
}

public class BinaryInPlaceTests
{
    [Fact]
    public void Test_add_in_place_matches_functional()
    {
        var ttA = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 6 });
        var ttB = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 6 });
        ttA.Build();
        ttB.Build();
        double[] xs = { -0.5, 0.0, 0.5 };
        var functional = ttA + ttB;
        ttA.AddInPlace(ttB);
        foreach (double x in xs)
            TestFixtures.AssertClose(functional.Eval(new[] { x }), ttA.Eval(new[] { x }), atol: 1e-10);
    }

    [Fact]
    public void Test_sub_in_place_matches_functional()
    {
        var ttA = new ChebyshevTT(p => p[0] + 1.0, new[] { new[] { -1.0, 1.0 } }, new[] { 6 });
        var ttB = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 6 });
        ttA.Build();
        ttB.Build();
        var functional = ttA - ttB;
        ttA.SubInPlace(ttB);
        TestFixtures.AssertClose(functional.Eval(new[] { 0.3 }), ttA.Eval(new[] { 0.3 }), atol: 1e-10);
    }

    [Fact]
    public void Test_add_in_place_grid_mismatch_raises()
    {
        var ttA = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        var ttB = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 6 });
        ttA.Build();
        ttB.Build();
        Assert.Throws<ArgumentException>(() => ttA.AddInPlace(ttB));
    }
}

public class RoundingTests
{
    [Fact]
    public void Test_round_in_place_shrinks_rank_without_losing_accuracy()
    {
        // Build a sum that has artificially high rank, then round.
        var ttA = new ChebyshevTT(p => Math.Sin(p[0]) + Math.Sin(p[1]),
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 8, 8 }, maxRank: 8);
        var ttB = new ChebyshevTT(p => Math.Sin(p[0]) + Math.Sin(p[1]),
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 8, 8 }, maxRank: 8);
        ttA.Build();
        ttB.Build();
        // Block-diag sum has rank doubled.
        var sum = ttA + ttB;
        double evalBefore = sum.Eval(new[] { 0.3, -0.4 });
        sum.RoundInPlace(1e-10);
        double evalAfter = sum.Eval(new[] { 0.3, -0.4 });
        TestFixtures.AssertClose(evalBefore, evalAfter, atol: 1e-8);
    }

    [Fact]
    public void Test_round_in_place_idempotent()
    {
        var ttA = TestFixtures.TtAlgebraF;
        var sum = ttA + ttA;
        sum.RoundInPlace(1e-10);
        var ranksBefore = sum.TtRanks;
        sum.RoundInPlace(1e-10);
        var ranksAfter = sum.TtRanks;
        Assert.Equal(ranksBefore, ranksAfter);
    }
}

public class ScalarAlgebraTests
{
    public static IEnumerable<object[]> NonFiniteScalars()
    {
        yield return new object[] { double.NaN };
        yield return new object[] { double.PositiveInfinity };
        yield return new object[] { double.NegativeInfinity };
    }

    [Fact]
    public void Test_scalar_mul_returns_tt()
    {
        var tt = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        tt.Build();
        var result = tt * 2.5;
        Assert.IsType<ChebyshevTT>(result);
    }

    [Fact]
    public void Test_scalar_mul_eval_scales()
    {
        var tt = TestFixtures.TtAlgebraF;
        var result = tt * 3.0;
        foreach (double[] p in new[] { new[] { -0.5, 0.0 }, new[] { 0.5, 0.5 }, new[] { 0.0, -0.7 } })
            TestFixtures.AssertClose(3.0 * tt.Eval(p), result.Eval(p), atol: 1e-10);
    }

    [Fact]
    public void Test_rmul_works()
    {
        var tt = TestFixtures.TtAlgebraF;
        var lhs = 2.5 * tt;
        var rhs = tt * 2.5;
        foreach (double[] p in new[] { new[] { 0.3, -0.4 } })
            TestFixtures.AssertClose(lhs.Eval(p), rhs.Eval(p), atol: 1e-12);
    }

    [Fact]
    public void Test_truediv_scalar()
    {
        var tt = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        tt.Build();
        var result = tt / 2.0;
        TestFixtures.AssertClose(0.2, result.Eval(new[] { 0.4 }), atol: 1e-10);
    }

    [Fact]
    public void Test_truediv_by_zero_raises()
    {
        var tt = TestFixtures.TtAlgebraF;
        Assert.Throws<DivideByZeroException>(() => tt / 0.0);
    }

    [Theory]
    [MemberData(nameof(NonFiniteScalars))]
    public void Test_scalar_mul_rejects_non_finite_scalar(double scalar)
    {
        var tt = TestFixtures.TtAlgebraF;

        var ex = Assert.Throws<ArgumentOutOfRangeException>(() => tt * scalar);
        Assert.Equal("scalar", ex.ParamName);

        ex = Assert.Throws<ArgumentOutOfRangeException>(() => scalar * tt);
        Assert.Equal("scalar", ex.ParamName);
    }

    [Theory]
    [MemberData(nameof(NonFiniteScalars))]
    public void Test_scalar_div_rejects_non_finite_scalar(double scalar)
    {
        var tt = TestFixtures.TtAlgebraF;

        var ex = Assert.Throws<ArgumentOutOfRangeException>(() => tt / scalar);
        Assert.Equal("scalar", ex.ParamName);
    }

    [Fact]
    public void Test_unary_neg()
    {
        var tt = new ChebyshevTT(p => Math.Sin(p[0]),
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 });
        tt.Build();
        var neg = -tt;
        TestFixtures.AssertClose(-tt.Eval(new[] { 0.5 }), neg.Eval(new[] { 0.5 }), atol: 1e-10);
    }

    [Fact]
    public void Test_scalar_mul_zero_yields_zero_tt()
    {
        var tt = TestFixtures.TtAlgebraF;
        var zero = tt * 0.0;
        foreach (double[] p in new[] { new[] { 0.3, -0.4 }, new[] { -0.7, 0.1 } })
            TestFixtures.AssertClose(0.0, zero.Eval(p), atol: 1e-12);
    }

    [Fact]
    public void Test_scalar_mul_function_null_on_result()
    {
        var tt = TestFixtures.TtAlgebraF;
        var result = tt * 2.0;
        Assert.Throws<InvalidOperationException>((Action)(() => result.Build()));
    }

    [Fact]
    public void Test_unbuilt_scalar_operations_raise_invalid_operation()
    {
        var tt = new ChebyshevTT(p => p[0] + p[1],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 5, 5 });

        Assert.Throws<InvalidOperationException>(() => { var _ = tt * 2.0; });
        Assert.Throws<InvalidOperationException>(() => { var _ = 2.0 * tt; });
        Assert.Throws<InvalidOperationException>(() => { var _ = tt / 2.0; });
        Assert.Throws<InvalidOperationException>(() => { var _ = -tt; });
        Assert.Throws<InvalidOperationException>(() => tt.ScalarMulInPlace(2.0));
        Assert.Throws<InvalidOperationException>(() => tt.ScalarDivInPlace(2.0));
        Assert.Throws<InvalidOperationException>(() => tt.NegateInPlace());
    }
}

public class ScalarInPlaceTests
{
    public static IEnumerable<object[]> NonFiniteScalars()
    {
        yield return new object[] { double.NaN };
        yield return new object[] { double.PositiveInfinity };
        yield return new object[] { double.NegativeInfinity };
    }

    private static ChebyshevTT CreateBuiltTt()
    {
        var tt = new ChebyshevTT(
            p => p[0] + p[1],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 5, 5 },
            maxRank: 3,
            tolerance: 1e-8);
        tt.Build(seed: 0);
        return tt;
    }

    [Fact]
    public void Test_scalar_mul_in_place_mutates()
    {
        var tt = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        tt.Build();
        double before = tt.Eval(new[] { 0.5 });
        tt.ScalarMulInPlace(2.0);
        TestFixtures.AssertClose(2.0 * before, tt.Eval(new[] { 0.5 }), atol: 1e-10);
    }

    [Fact]
    public void Test_scalar_div_in_place()
    {
        var tt = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        tt.Build();
        tt.ScalarDivInPlace(4.0);
        TestFixtures.AssertClose(0.2, tt.Eval(new[] { 0.8 }), atol: 1e-10);
    }

    [Fact]
    public void Test_scalar_div_in_place_by_zero_raises()
    {
        var tt = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        tt.Build();
        Assert.Throws<DivideByZeroException>(() => tt.ScalarDivInPlace(0.0));
    }

    [Theory]
    [MemberData(nameof(NonFiniteScalars))]
    public void Test_scalar_mul_in_place_rejects_non_finite_scalar(double scalar)
    {
        var tt = CreateBuiltTt();

        var ex = Assert.Throws<ArgumentOutOfRangeException>(() => tt.ScalarMulInPlace(scalar));
        Assert.Equal("scalar", ex.ParamName);
    }

    [Theory]
    [MemberData(nameof(NonFiniteScalars))]
    public void Test_scalar_div_in_place_rejects_non_finite_scalar(double scalar)
    {
        var tt = CreateBuiltTt();

        var ex = Assert.Throws<ArgumentOutOfRangeException>(() => tt.ScalarDivInPlace(scalar));
        Assert.Equal("scalar", ex.ParamName);
    }

    [Fact]
    public void Test_negate_in_place()
    {
        var tt = new ChebyshevTT(p => p[0] + 1.0, new[] { new[] { -1.0, 1.0 } }, new[] { 5 });
        tt.Build();
        double before = tt.Eval(new[] { 0.3 });
        tt.NegateInPlace();
        TestFixtures.AssertClose(-before, tt.Eval(new[] { 0.3 }), atol: 1e-10);
    }
}

public class TtAlgebraCoverageTests
{
    [Fact]
    public void Test_3d_addition_linearity_covers_block_diag_middle_core()
    {
        // 3D sum exercises AddCores' interior-core block-diagonal branch (k != 0 && k != d-1).
        // Verifies both the algorithm AND that the represented function adds linearly.
        var domain = new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } };
        var nNodes = new[] { 8, 8, 8 };
        var ttA = new ChebyshevTT(p => Math.Sin(p[0]) + 0.5 * p[1], domain, nNodes,
            tolerance: 1e-8, maxRank: 6);
        var ttB = new ChebyshevTT(p => Math.Cos(p[2]) * p[0], domain, nNodes,
            tolerance: 1e-8, maxRank: 6);
        ttA.Build(seed: 11);
        ttB.Build(seed: 13);

        var sum = ttA + ttB;
        var pts = new[]
        {
            new[] { 0.1, -0.2, 0.3 },
            new[] { 0.5, 0.5, -0.5 },
            new[] { -0.7, 0.4, 0.9 },
        };
        foreach (var p in pts)
        {
            double expected = ttA.Eval(p) + ttB.Eval(p);
            double actual = sum.Eval(p);
            Assert.True(Math.Abs(expected - actual) < 1e-9,
                $"3D + linearity broke at point [{string.Join(", ", p)}]: {expected} vs {actual}");
        }
    }

    [Fact]
    public void Test_binary_op_raises_on_num_dim_mismatch()
    {
        var tt2D = new ChebyshevTT(p => p[0] + p[1],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 5, 5 },
            tolerance: 1e-4, maxRank: 3);
        var tt3D = new ChebyshevTT(p => p[0],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 5, 5, 5 }, tolerance: 1e-4, maxRank: 3);
        tt2D.Build(seed: 1);
        tt3D.Build(seed: 2);
        Assert.Throws<ArgumentException>(() => tt2D + tt3D);
    }
}

public class TensorTrainAlgebraKernelTests
{
    [Fact]
    public void Test_internal_algebra_matches_dense_contraction()
    {
        var a = new[]
        {
            Core(1, 2, 2, (l, j, r) => 0.3 + j - 0.4 * r),
            Core(2, 3, 2, (l, j, r) => 0.1 * (1 + l) - 0.2 * j + 0.35 * r),
            Core(2, 2, 1, (l, j, r) => -0.5 + 0.25 * l + 0.75 * j),
        };
        var b = new[]
        {
            Core(1, 2, 1, (l, j, r) => -0.2 + 0.6 * j),
            Core(1, 3, 3, (l, j, r) => 0.4 - 0.15 * j + 0.2 * r),
            Core(3, 2, 1, (l, j, r) => 0.7 - 0.1 * l - 0.3 * j),
        };

        double[] denseA = ToDense(a);
        double[] denseB = ToDense(b);
        double[] denseSum = denseA.Zip(denseB, (x, y) => x + y).ToArray();

        var sum = TensorTrainAlgebra.AddCores(a, b);
        AssertDenseClose(denseSum, ToDense(sum), 1e-12);

        var scaled = TensorTrainAlgebra.ScalarMulCores(a, -2.0);
        AssertDenseClose(denseA.Select(x => -2.0 * x).ToArray(), ToDense(scaled), 1e-12);
        scaled[0].Data[0] += 123.0;
        AssertDenseClose(denseA, ToDense(a), 1e-12);

        double expectedInner = denseA.Zip(denseB, (x, y) => x * y).Sum();
        TestFixtures.AssertClose(expectedInner, TensorTrainAlgebra.InnerProductCores(a, b), atol: 1e-12);

        var rounded = TensorTrainAlgebra.RoundCores(sum, maxRank: 10, tolerance: 0.0);
        AssertDenseClose(denseSum, ToDense(rounded), 1e-10);
    }

    [Fact]
    public void Test_orth_right_sweep_handles_wide_transposed_unfolding()
    {
        var cores = new[]
        {
            Core(1, 2, 5, (l, j, r) => 0.2 + 0.1 * j - 0.05 * r),
            Core(5, 2, 1, (l, j, r) => -0.3 + 0.2 * l + 0.4 * j),
        };
        double[] before = ToDense(cores);

        TensorTrainKernel.OrthRightSweep(cores, position: 0);

        AssertDenseClose(before, ToDense(cores), 1e-10);
    }

    private static TensorTrainKernel.TtCore Core(
        int rLeft,
        int nNodes,
        int rRight,
        Func<int, int, int, double> value)
    {
        var core = new TensorTrainKernel.TtCore(rLeft, nNodes, rRight);
        for (int l = 0; l < rLeft; l++)
            for (int j = 0; j < nNodes; j++)
                for (int r = 0; r < rRight; r++)
                    core[l, j, r] = value(l, j, r);
        return core;
    }

    private static double[] ToDense(TensorTrainKernel.TtCore[] cores)
    {
        int[] shape = cores.Select(c => c.NNodes).ToArray();
        int total = shape.Aggregate(1, (acc, n) => acc * n);
        var dense = new double[total];
        var index = new int[shape.Length];

        for (int flat = 0; flat < total; flat++)
        {
            int rem = flat;
            for (int d = shape.Length - 1; d >= 0; d--)
            {
                index[d] = rem % shape[d];
                rem /= shape[d];
            }

            double[] state = { 1.0 };
            for (int d = 0; d < cores.Length; d++)
            {
                var core = cores[d];
                var next = new double[core.RRight];
                for (int l = 0; l < core.RLeft; l++)
                    for (int r = 0; r < core.RRight; r++)
                        next[r] += state[l] * core[l, index[d], r];
                state = next;
            }
            dense[flat] = state[0];
        }

        return dense;
    }

    private static void AssertDenseClose(double[] expected, double[] actual, double atol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            TestFixtures.AssertClose(expected[i], actual[i], atol: atol);
    }

    [Fact]
    public void Arithmetic_keeps_the_rank_cap_given_to_Reorder()
    {
        var tt = new ChebyshevTT(
            x => (1 + 0.7 * x[0] * x[1]) * (1 + 0.4 * x[2] * x[3]),
            [[-1, 1], [-1, 1], [-1, 1], [-1, 1]], [3, 3, 3, 3], maxRank: 2, tolerance: 1e-12);
        tt.Build(method: "svd");
        var reordered = tt.Reorder([0, 2, 1, 3], maxRank: 4);

        foreach (var same in new[] { reordered + 0 * reordered, reordered - 0 * reordered, (reordered + reordered) / 2 })
            Assert.Equal(2.38, same.Eval([-1, -1, -1, -1]), 12);
    }
}
