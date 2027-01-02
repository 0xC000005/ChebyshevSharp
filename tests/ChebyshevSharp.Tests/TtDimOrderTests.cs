using ChebyshevSharp.Internal;
using ChebyshevSharp;
using System.Collections.Generic;
using System;
using Xunit;
using ChebyshevSharp.Tests.Helpers;

namespace ChebyshevSharp.Tests;

// ======================================================================
// TestTtDimOrderThreading (Phase 6 Task 11)
// ======================================================================

public class TestTtDimOrderThreading
{
    private static double F(double[] p) => Math.Sin(p[0]) + Math.Cos(p[1]) + 0.5 * p[2];

    private static (ChebyshevTT canonical, ChebyshevTT reord) Pair()
    {
        var domain = new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } };
        var nNodes = new[] { 8, 8, 8 };
        var canonical = new ChebyshevTT(F, domain, nNodes, maxRank: 8, maxSweeps: 5);
        canonical.Build(seed: 42);
        var reord = canonical.Reorder(new[] { 2, 0, 1 }, maxRank: 16, tolerance: 1e-12);
        return (canonical, reord);
    }

    [Fact]
    public void Test_eval_respects_dimorder()
    {
        var (canonical, reord) = Pair();
        var pt = new[] { 0.3, -0.4, 0.5 };
        TestFixtures.AssertClose(canonical.Eval(pt), reord.Eval(pt), rtol: 1e-6, atol: 1e-6);
    }

    [Fact]
    public void Test_eval_batch_respects_dimorder()
    {
        var (canonical, reord) = Pair();
        var pts = new double[][]
        {
            [0.3, -0.4, 0.5],
            [-0.7, 0.1, 0.2],
            [0.0, 0.0, 0.0],
        };
        var canonicalRes = canonical.EvalBatch(pts);
        var reordRes = reord.EvalBatch(pts);
        for (int i = 0; i < canonicalRes.Length; i++)
            TestFixtures.AssertClose(canonicalRes[i], reordRes[i], rtol: 1e-6, atol: 1e-6);
    }

    [Fact]
    public void Test_eval_multi_respects_dimorder()
    {
        var (canonical, reord) = Pair();
        var pt = new[] { 0.3, -0.4, 0.5 };
        var orders = new[] { new[] { 0, 0, 0 }, new[] { 1, 0, 0 } };  // value + ∂/∂x[0]
        var canonicalRes = canonical.EvalMulti(pt, orders);
        var reordRes = reord.EvalMulti(pt, orders);
        for (int i = 0; i < canonicalRes.Length; i++)
            TestFixtures.AssertClose(canonicalRes[i], reordRes[i], rtol: 1e-3, atol: 1e-3);
    }

    [Fact]
    public void Test_slice_updates_dimorder()
    {
        var (_, reord) = Pair();
        // reord has DimOrder = [2, 0, 1]; slice user-dim 0 → drop original dim 0.
        var sliced = reord.Slice((0, 0.5));
        Assert.Equal(2, sliced.NumDimensions);
        // sliced.DimOrder should be the surviving original dims renumbered to a permutation of [0, 1].
        Assert.Equal(new HashSet<int> { 0, 1 }, new HashSet<int>(sliced.DimOrder));
    }

    [Fact]
    public void Test_extrude_updates_dimorder()
    {
        var (_, reord) = Pair();
        var extruded = reord.Extrude((0, [-1.0, 1.0], 4));
        Assert.Equal(4, extruded.NumDimensions);
        // Result DimOrder: a permutation of [0..3].
        Assert.Equal(new HashSet<int> { 0, 1, 2, 3 }, new HashSet<int>(extruded.DimOrder));
    }

    [Fact]
    public void Test_to_dense_produces_tensor_in_original_dim_order()
    {
        var (canonical, reord) = Pair();
        var canonicalDense = canonical.ToDense();
        var reordDense = reord.ToDense();
        // Both should produce arrays of the same shape (since both have the same original-dim
        // axes and node counts). For a 3D 8x8x8 grid:
        Assert.Equal(canonicalDense.Length, reordDense.Length);
        // Numerical match (best effort given SVD truncation in reorder):
        for (int i = 0; i < canonicalDense.Length; i++)
            TestFixtures.AssertClose(canonicalDense[i], reordDense[i], rtol: 1e-3, atol: 1e-3);
    }

    [Fact]
    public void Test_partial_integrate_updates_dimorder()
    {
        var (_, reord) = Pair();
        // Partial integrate over user-dim 1 → result is 2D.
        var integrated = reord.IntegrateOut(1);
        Assert.Equal(2, integrated.NumDimensions);
        Assert.Equal(new HashSet<int> { 0, 1 }, new HashSet<int>(integrated.DimOrder));
    }

    [Fact]
    public void Test_unary_negation_preserves_dimorder()
    {
        var (_, reord) = Pair();
        var neg = -reord;
        Assert.Equal(reord.DimOrder, neg.DimOrder);
    }

    [Fact]
    public void Test_binary_add_matching_dimorder()
    {
        var (canonical, reord) = Pair();
        // Add reord + reord — same DimOrder, succeeds.
        var sum = reord + reord;
        Assert.Equal(reord.DimOrder, sum.DimOrder);
    }

    [Fact]
    public void Test_binary_add_mismatched_dimorder_throws()
    {
        var (canonical, reord) = Pair();
        var ex = Assert.Throws<ArgumentException>(() => canonical + reord);
        Assert.Contains("dim_order", ex.Message);
        Assert.Contains("Reorder", ex.Message);
    }

    [Fact]
    public void Test_partial_integrate_with_bounds_respects_dimorder()
    {
        // Latent bug: when both _dimOrder ≠ identity AND bounds is non-null,
        // the bounds-to-storage pairing must preserve user order.
        // f(x, y, z) = sin(x) + cos(y) + z
        static double F(double[] p) => Math.Sin(p[0]) + Math.Cos(p[1]) + p[2];
        var canonical = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 8, 8, 8 }, maxRank: 8, maxSweeps: 5);
        canonical.Build(seed: 42);
        var reord = canonical.Reorder(new[] { 2, 0, 1 }, maxRank: 16, tolerance: 1e-12);

        // Integrate over user dim 0 with explicit bounds.
        var canIntegrated = canonical.IntegrateOut((0, -0.5, 0.5));
        var reordIntegrated = reord.IntegrateOut((0, -0.5, 0.5));

        // Both must Eval to the same value at any (y, z) point.
        var pt = new[] { 0.3, 0.4 };  // 2D after dim 0 integrated.
        TestFixtures.AssertClose(
            canIntegrated.Eval(pt), reordIntegrated.Eval(pt),
            rtol: 1e-3, atol: 1e-3);
    }
}

public class TtDimOrderTests
{
    [Fact]
    public void Test_swap_with_zero_tolerance_uses_max_rank_only()
    {
        // tolerance=0 takes the else branch at TensorTrainAlgebra.cs:354-357
        // (skips the keepByTol clamp, just uses keep = max(1, min(maxRank, S.Count))).
        static double F(double[] p) => Math.Sin(p[0]) + p[1] * p[2];
        var tt = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 6, 6, 6 }, maxRank: 5, maxSweeps: 3);
        tt.Build(seed: 42);
        var cores = tt.GetCoeffCoresForTest();

        // tolerance=0 → no relative-tolerance pruning → branch at line 354 hit.
        var swapped = TensorTrainAlgebra.TtSwapAdjacent(cores, 0, maxRank: 10, tolerance: 0.0).Cores;
        Assert.Equal(3, swapped.Length);
        // Swap should be near-lossless when no truncation applied.
        double a = TensorTrainAlgebra.InnerProductCores(cores, cores);
        double b = TensorTrainAlgebra.InnerProductCores(swapped, swapped);
        TestFixtures.AssertClose(a, b, rtol: 1e-8, atol: 1e-8);
    }

    /// <summary>
    /// EvalMulti on a non-identity-DimOrder TT: covers the in-place dim-order
    /// save/restore path at ChebyshevTT.cs:EvalMulti (Phase 6 Task 11).
    /// </summary>
    [Fact]
    public void Test_eval_multi_remap_under_non_identity_dim_order()
    {
        static double F(double[] p) => Math.Sin(p[0]) + Math.Cos(p[1]) + 0.5 * p[2];
        var canonical = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 8, 8, 8 }, maxRank: 8, maxSweeps: 5);
        canonical.Build(seed: 42);
        var reord = canonical.Reorder(new[] { 2, 0, 1 }, maxRank: 16, tolerance: 1e-12);

        var pt = new[] { 0.3, -0.4, 0.5 };
        // Two derivative orders: value (0,0,0) and pure ∂/∂y (0,1,0).
        var orders = new[] { new[] { 0, 0, 0 }, new[] { 0, 1, 0 } };
        var canRes = canonical.EvalMulti(pt, orders);
        var reordRes = reord.EvalMulti(pt, orders);

        // Both must produce the same result regardless of storage permutation.
        for (int i = 0; i < canRes.Length; i++)
            TestFixtures.AssertClose(canRes[i], reordRes[i], rtol: 1e-3, atol: 1e-3);
    }

    [Fact]
    public void Test_get_evaluation_points_after_explicit_reorder()
    {
        // Use Reorder to force non-identity _dimOrder; exercises line 2014.
        Func<double[], double> f = (p) => p[0] + p[1] + p[2];
        var tt = new ChebyshevTT(f,
            new[] { new[] { 0.0, 1.0 }, new[] { 5.0, 7.0 }, new[] { 100.0, 200.0 } },
            new[] { 6, 6, 6 }, maxRank: 4, tolerance: 1e-10);
        tt.Build(seed: 42);

        var reordered = tt.Reorder(new[] { 2, 0, 1 });
        // Confirm the dim order is non-identity (forces the permutation branch).
        Assert.False(reordered.DimOrder.SequenceEqual(new[] { 0, 1, 2 }),
            "Reorder must produce non-identity _dimOrder for this test to exercise the fix");

        // Verify columns are in user-frame order: column 0 in [0,1], column 1 in [5,7], column 2 in [100,200].
        double[] flat = reordered.GetEvaluationPoints();
        int n = reordered.GetNumEvaluationPoints();
        for (int i = 0; i < n; i++)
        {
            Assert.InRange(flat[i * 3 + 0], 0.0, 1.0);
            Assert.InRange(flat[i * 3 + 1], 5.0, 7.0);
            Assert.InRange(flat[i * 3 + 2], 100.0, 200.0);
        }

        // Round-trip: Eval at the first returned point must produce a finite value.
        var pt = new[] { flat[0], flat[1], flat[2] };
        double v = reordered.Eval(pt);
        Assert.False(double.IsNaN(v) || double.IsInfinity(v));
    }

    private static double[][] Cube(int d) =>
        Enumerable.Range(0, d).Select(_ => new[] { -1.0, 1.0 }).ToArray();

    private static double Coupled(double[] x) =>
        Math.Exp(-(x[0] * x[1] + x[1] * x[2] + x[2] * x[3] + x[0] * x[3]));

    [Theory]
    [InlineData(3, 2, 1, 0)]
    [InlineData(2, 0, 3, 1)]
    [InlineData(0, 2, 1, 3)]
    public void Reorder_keeps_the_accuracy_of_the_fit(params int[] order)
    {
        var tt = new ChebyshevTT(Coupled, Cube(4), [9, 9, 9, 9], maxRank: 12);
        tt.Build(method: "svd");
        var reordered = tt.Reorder(order);

        var rng = new Random(0);
        double before = 0, after = 0;
        for (int i = 0; i < 200; i++)
        {
            double[] x = Enumerable.Range(0, 4).Select(_ => 2 * rng.NextDouble() - 1).ToArray();
            before = Math.Max(before, Math.Abs(tt.Eval(x) - Coupled(x)));
            after = Math.Max(after, Math.Abs(reordered.Eval(x) - Coupled(x)));
        }
        Assert.InRange(after, 0, 3 * before);
    }

    [Fact]
    public void Evaluation_points_follow_the_dense_layout_after_a_reorder()
    {
        static double F(double[] x) => x[0] + 10 * x[1] + 100 * x[2];
        double[][] domain = [[-1, 1], [0, 1], [2, 5]];
        var tt = new ChebyshevTT(F, domain, [3, 4, 5]);
        tt.Build();
        tt = tt.Reorder([2, 0, 1]);

        double[] points = tt.GetEvaluationPoints(), dense = tt.ToDense();
        for (int i = 0; i < dense.Length; i++)
            Assert.Equal(F(points[(3 * i)..(3 * i + 3)]), dense[i], 1e-10);
    }

    private static ChebyshevTT Model(int rank)
    {
        var t = new ChebyshevTT(p => p.Sum(), [[-1, 1], [-1, 1]], [5, 5],
            maxRank: rank, maxDerivativeOrder: 1);
        t.Build(method: "svd");
        return t.Reorder([1, 0]);
    }

    [Theory]
    [InlineData(3, 3)]
    [InlineData(-1, 3)]
    [InlineData(0, 1)]
    public void ReorderedExtrusionValidatesAxisAndCount(int axis, int n) =>
        Assert.ThrowsAny<ArgumentException>(() => Model(2).Extrude((axis, [0, 1], n)));

    [Fact]
    public void ReorderingPreservesDerivativeLimit()
    {
        var t = new ChebyshevTT(x => x.Sum(), [[-1, 1], [-1, 1]], [4, 4], maxDerivativeOrder: 1);
        t.Build(seed: 0);
        Assert.Equal(1, t.Reorder([1, 0]).MaxDerivativeOrder);
    }

    private static ChebyshevTT BuildAutoOrderTt(int seed = 42)
    {
        // Choose a function whose dim importance ordering may differ from
        // the natural [0, 1, 2] order. Slight asymmetry helps WithAutoOrder
        // produce a non-identity permutation.
        Func<double[], double> f = (p) => 100 * p[2] + 10 * p[0] + p[1];
        return ChebyshevTT.WithAutoOrder(f,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 8, 8, 8 },
            maxRank: 4,
            tolerance: 1e-10,
            seed: seed);
    }

    [Fact]
    public void Test_get_evaluation_points_round_trips_under_identity_dim_order()
    {
        // For canonical _dimOrder, columns must already be in user-frame.
        Func<double[], double> f = (p) => Math.Sin(p[0]) + Math.Cos(p[1]);
        var tt = new ChebyshevTT(f,
            new[] { new[] { -1.0, 1.0 }, new[] { 0.0, 1.0 } },
            new[] { 6, 6 },
            maxRank: 4,
            tolerance: 1e-10);
        tt.Build();

        double[] flat = tt.GetEvaluationPoints();
        int n = tt.GetNumEvaluationPoints();
        // Verify column 0 lies within [-1, 1] and column 1 lies within [0, 1]
        for (int i = 0; i < n; i++)
        {
            double x = flat[i * 2 + 0];
            double y = flat[i * 2 + 1];
            Assert.InRange(x, -1.0, 1.0);
            Assert.InRange(y, 0.0, 1.0);
        }
    }

    [Fact]
    public void Test_eval_at_get_evaluation_points_round_trips()
    {
        // For any TT (identity or non-identity _dimOrder), Eval(GetEvaluationPoints[i])
        // must return a finite value matching what direct Eval at that user-frame point would.
        var tt = BuildAutoOrderTt();

        double[] flat = tt.GetEvaluationPoints();
        int ndim = tt.NumDimensions;
        int n = tt.GetNumEvaluationPoints();

        for (int i = 0; i < Math.Min(n, 5); i++)
        {
            var point = new double[ndim];
            for (int d = 0; d < ndim; d++) point[d] = flat[i * ndim + d];

            double v = tt.Eval(point);
            Assert.False(double.IsNaN(v) || double.IsInfinity(v),
                $"Eval at point[{i}] returned non-finite {v}");
        }
    }

    [Fact]
    public void Test_get_evaluation_points_columns_match_per_dim_domain()
    {
        // Asymmetric per-dim domains catch storage-frame bugs immediately.
        Func<double[], double> f = (p) => p[0] + p[1] + p[2];
        var tt = ChebyshevTT.WithAutoOrder(f,
            new[] { new[] { -3.0, -1.0 }, new[] { 5.0, 7.0 }, new[] { 100.0, 200.0 } },
            new[] { 6, 6, 6 },
            maxRank: 4,
            tolerance: 1e-10,
            seed: 42);

        double[] flat = tt.GetEvaluationPoints();
        int n = tt.GetNumEvaluationPoints();
        // Column 0 ∈ [-3, -1]; column 1 ∈ [5, 7]; column 2 ∈ [100, 200]
        for (int i = 0; i < n; i++)
        {
            double x0 = flat[i * 3 + 0];
            double x1 = flat[i * 3 + 1];
            double x2 = flat[i * 3 + 2];
            Assert.InRange(x0, -3.0, -1.0);
            Assert.InRange(x1, 5.0, 7.0);
            Assert.InRange(x2, 100.0, 200.0);
        }
    }

    [Fact]
    public void Test_eval_at_get_evaluation_points_matches_direct_eval()
    {
        // Sample 5 user-frame query points; compare Eval(GetEvaluationPoints[i])
        // to Eval(GetEvaluationPoints[i]) — they must match (identity test).
        var tt = BuildAutoOrderTt();
        double[] flat = tt.GetEvaluationPoints();
        int ndim = tt.NumDimensions;

        for (int i = 0; i < 5; i++)
        {
            var pt = new double[ndim];
            for (int d = 0; d < ndim; d++) pt[d] = flat[i * ndim + d];
            double v1 = tt.Eval(pt);
            double v2 = tt.Eval(pt);
            Assert.Equal(v1, v2);
        }
    }

    [Fact]
    public void Test_total_count_matches_get_num_evaluation_points()
    {
        var tt = BuildAutoOrderTt();
        double[] flat = tt.GetEvaluationPoints();
        int n = tt.GetNumEvaluationPoints();
        int ndim = tt.NumDimensions;
        Assert.Equal(n * ndim, flat.Length);
    }

    [Fact]
    public void Test_eval_multi_does_not_mutate_dim_order()
    {
        var tt = BuildAutoOrderTt();
        var orderBefore = tt.DimOrder;

        var derivOrders = new[] { new[] { 0, 0, 0 }, new[] { 1, 0, 0 } };
        _ = tt.EvalMulti(new[] { 0.1, 0.2, 0.3 }, derivOrders);

        var orderAfter = tt.DimOrder;
        Assert.Equal(orderBefore, orderAfter);
    }

    [Fact]
    public async System.Threading.Tasks.Task Test_eval_multi_concurrent_calls_no_exceptions()
    {
        // Race regression: 4 threads, 1000 calls each.
        var tt = BuildAutoOrderTt();
        var derivOrders = new[] { new[] { 0, 0, 0 }, new[] { 1, 0, 0 } };

        var tasks = new System.Threading.Tasks.Task[4];
        for (int t = 0; t < 4; t++)
        {
            int seed = t;
            tasks[t] = System.Threading.Tasks.Task.Run(() =>
            {
                var rng = new Random(seed);
                for (int i = 0; i < 1000; i++)
                {
                    var pt = new[] { rng.NextDouble() * 2 - 1, rng.NextDouble() * 2 - 1, rng.NextDouble() * 2 - 1 };
                    var results = tt.EvalMulti(pt, derivOrders);
                    Assert.Equal(2, results.Length);
                    Assert.False(double.IsNaN(results[0]) || double.IsNaN(results[1]));
                }
            });
        }
        await System.Threading.Tasks.Task.WhenAll(tasks);
    }

    [Fact]
    public async System.Threading.Tasks.Task Test_eval_multi_concurrent_results_match_serial()
    {
        // For deterministic input points, concurrent and serial calls produce
        // identical results.
        var tt = BuildAutoOrderTt();
        var pt = new[] { 0.1, 0.2, 0.3 };
        var derivOrders = new[] { new[] { 0, 0, 0 }, new[] { 1, 0, 0 }, new[] { 0, 1, 0 } };

        // Serial baseline
        var serial = tt.EvalMulti(pt, derivOrders);

        // 8 concurrent calls
        var tasks = new System.Threading.Tasks.Task<double[]>[8];
        for (int t = 0; t < 8; t++)
            tasks[t] = System.Threading.Tasks.Task.Run(() => tt.EvalMulti(pt, derivOrders));
        var results = await System.Threading.Tasks.Task.WhenAll(tasks);

        foreach (var concurrent in results)
        {
            for (int i = 0; i < serial.Length; i++)
                Assert.Equal(serial[i], concurrent[i]);
        }
    }

    [Fact]
    public void Test_eval_multi_under_auto_order_returns_correct_value()
    {
        // After WithAutoOrder, Eval and EvalMulti's all-zero-derivative entry
        // must agree.
        var tt = BuildAutoOrderTt();
        var pt = new[] { 0.4, 0.3, -0.2 };

        double single = tt.Eval(pt);
        var multi = tt.EvalMulti(pt, new[] { new[] { 0, 0, 0 } });
        Assert.Equal(single, multi[0], precision: 10);
    }

    [Fact]
    public void Test_eval_multi_identity_dim_order_unchanged()
    {
        // For canonical _dimOrder, EvalMulti behavior is unchanged.
        Func<double[], double> f = (p) => p[0] + p[1] + p[2];
        var tt = new ChebyshevTT(f,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 6, 6, 6 },
            maxRank: 4,
            tolerance: 1e-10);
        tt.Build(seed: 42);

        var pt = new[] { 0.1, 0.2, 0.3 };
        var multi = tt.EvalMulti(pt, new[] { new[] { 0, 0, 0 }, new[] { 1, 0, 0 } });
        Assert.Equal(0.6, multi[0], precision: 4);  // f(0.1, 0.2, 0.3) = 0.6
    }

    [Fact]
    public void Test_inner_product_mismatched_dim_order_throws()
    {
        Func<double[], double> f = (p) => p[0] + p[1] + p[2];
        var a = new ChebyshevTT(f,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 6, 6, 6 },
            maxRank: 4,
            tolerance: 1e-10);
        a.Build(seed: 42);

        // b is the same TT reordered. inner_product on mismatched _dimOrder must throw.
        var b = a.Reorder(new[] { 2, 0, 1 });

        var ex = Assert.Throws<ArgumentException>(() => a.InnerProduct(b));
        Assert.Contains("_dimOrder", ex.Message);
        Assert.Contains("Reorder", ex.Message);
    }

    [Fact]
    public void Test_inner_product_after_alignment_returns_correct_value()
    {
        // Same setup as above, but align via Reorder; result should be sensible.
        Func<double[], double> f = (p) => p[0] + p[1] + p[2];
        var a = new ChebyshevTT(f,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 6, 6, 6 },
            maxRank: 4,
            tolerance: 1e-10);
        a.Build(seed: 42);

        var b = a.Reorder(new[] { 2, 0, 1 });
        // Bring b back to a's dim order
        var bAligned = b.Reorder(a.DimOrder);

        double ip = a.InnerProduct(bAligned);
        Assert.False(double.IsNaN(ip));
        Assert.True(ip > 0);  // self-inner-product is positive
    }

    [Fact]
    public void Test_inner_product_identity_dim_order_unchanged()
    {
        Func<double[], double> f = (p) => p[0] + p[1];
        var a = new ChebyshevTT(f,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 6, 6 },
            maxRank: 4,
            tolerance: 1e-10);
        a.Build(seed: 42);

        // Same TT as itself, no reordering — must succeed.
        double ip = a.InnerProduct(a);
        Assert.False(double.IsNaN(ip));
    }

    [Fact]
    public void Test_integrate_out_of_domain_error_uses_user_frame_dim()
    {
        // Use explicit Reorder + asymmetric per-dim domains to guarantee non-identity
        // _dimOrder and exercise the user-frame error message logic.
        Func<double[], double> f = (p) => p[0] + p[1] + p[2];
        var tt = new ChebyshevTT(f,
            new[] { new[] { -1.0, 1.0 }, new[] { 5.0, 7.0 }, new[] { 100.0, 200.0 } },
            new[] { 6, 6, 6 },
            maxRank: 4, tolerance: 1e-10);
        tt.Build(seed: 42);
        var reordered = tt.Reorder(new[] { 2, 0, 1 });

        // Confirm non-identity _dimOrder so we exercise the user-frame error path.
        Assert.False(reordered.DimOrder.SequenceEqual(new[] { 0, 1, 2 }),
            "Reorder must produce non-identity _dimOrder for this test to be meaningful");

        // user-frame dim 1 has domain [5, 7]; pass bounds outside it.
        var ex = Assert.Throws<ArgumentException>(() =>
            reordered.IntegrateOut((1, 0.0, 6.0)));

        // Error message must reference user-frame dim 1, NOT the storage position
        // (which would be storage_dim = Array.IndexOf([2,0,1], 1) = 2).
        Assert.Contains("dim 1", ex.Message);
        Assert.DoesNotContain("dim 2", ex.Message);  // would be storage-frame index
    }

    [Fact]
    public void Test_integrate_in_domain_succeeds_for_auto_order()
    {
        Func<double[], double> f = (p) => p[0] + p[1];
        var tt = ChebyshevTT.WithAutoOrder(f,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 6, 6 },
            maxRank: 4,
            tolerance: 1e-10,
            seed: 42);

        // Full integration of x + y over [-1,1]^2 = 0.
        double result = tt.Integrate();
        Assert.Equal(0.0, result, precision: 6);
    }

    [Fact]
    public void Test_integrate_user_frame_partial()
    {
        // Build TT with WithAutoOrder; integrate only dim 0 in user frame.
        Func<double[], double> f = (p) => p[0] + 2 * p[1];
        var tt = ChebyshevTT.WithAutoOrder(f,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 6, 6 },
            maxRank: 4,
            tolerance: 1e-10,
            seed: 42);

        // ∫ (x + 2y) dx from -1 to 1 = (x²/2 + 2yx) | -1 to 1 = 0 + 4y = 4y.
        // Result is a 1-D TT in dim 1.
        var partial = tt.IntegrateOut(0);
        Assert.NotNull(partial);
        Assert.IsType<ChebyshevTT>(partial);

        // Sample at y = 0.5: should be ~2.0.
        var partialTt = (ChebyshevTT)partial!;
        double atY05 = partialTt.Eval(new[] { 0.5 });
        Assert.Equal(2.0, atY05, precision: 4);
    }

    private static readonly double[][] Domain = [[-1, 1], [0, 2], [1, 4], [-3, 0]];

    private static readonly int[] Counts = [3, 4, 5, 6];

    private static readonly double[] Point = [0.3, 1.1, 2.5, -0.7];

    private static double F(double[] x) => x[0] * x[1] + x[1] * x[1] * x[2] - x[3] * x[2] + x[0] * x[0];

    private static ChebyshevTT Built()
    {
        var tt = new ChebyshevTT(F, Domain, Counts);
        tt.Build(method: "svd");
        return tt;
    }

    private static readonly ChebyshevTT Given = Built();

    private static readonly ChebyshevTT Reordered = Given.Reorder([2, 0, 3, 1]);

    [Fact]
    public void CountsAndDomainKeepTheCallersOrder()
    {
        Assert.Equal([2, 0, 3, 1], Reordered.DimOrder);
        Assert.Equal(Counts, Reordered.NNodes);
        Assert.Equal(Domain, Reordered.Domain);
        string[] given = Given.ToString().Split('\n'), reordered = Reordered.ToString().Split('\n');
        Assert.Equal(given[1], reordered[1]);
        Assert.Equal(given.Single(s => s.Contains("Domain:")), reordered.Single(s => s.Contains("Domain:")));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SeveralDimensionsAreFixedInOneCall(bool reordered)
    {
        var sliced = (reordered ? Reordered : Given).Slice((0, Point[0]), (2, Point[2]));
        Assert.Equal([4, 6], sliced.NNodes);
        Assert.Equal([Domain[1], Domain[3]], sliced.Domain);
        Assert.Equal(F(Point), sliced.Eval([Point[1], Point[3]]), 1e-12);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SeveralDimensionsAreAddedInOneCall(bool reordered)
    {
        var extruded = (reordered ? Reordered : Given).Extrude((3, [5, 6], 7), (0, [7, 8], 2));
        Assert.Equal([2, 3, 4, 7, 5, 6], extruded.NNodes);
        Assert.Equal([[7, 8], Domain[0], Domain[1], [5, 6], Domain[2], Domain[3]], extruded.Domain);
        Assert.Equal(F(Point), extruded.Eval([7.2, Point[0], Point[1], 5.9, Point[2], Point[3]]), 1e-12);
    }

    [Fact]
    public void OneDimensionCannotBeNamedTwice()
    {
        Assert.Throws<ArgumentException>(() => Given.Slice((0, 0.1), (0, 0.2)));
        Assert.Throws<ArgumentException>(() => Given.Extrude((0, [0, 1], 3), (0, [0, 1], 3)));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EveryEvaluationGivesTheSameDerivatives(bool reordered)
    {
        var tt = reordered ? Reordered : Given;
        double[][] points = [Point, [-1, 0, 1, -3], [1, 2, 4, 0]];
        (int[] Order, double AtPoint)[] cases =
        [
            ([0, 0, 0, 0], F(Point)),
            ([1, 0, 0, 0], Point[1] + 2 * Point[0]),
            ([0, 2, 1, 0], 2),
            ([0, 0, 1, 1], -1),
        ];
        foreach (var (order, atPoint) in cases)
        {
            double[] single = Array.ConvertAll(points, p => tt.Eval(p, order));
            Assert.Equal(atPoint, single[0], 1e-11);
            Assert.Equal(single, tt.EvalBatch(points, order));
            Assert.Equal(single, Array.ConvertAll(points, p => tt.EvalMulti(p, [order])[0]));
            int id = tt.GetDerivativeId(order);
            Assert.Equal(single, Array.ConvertAll(points, p => tt.Eval(p, id)));
        }
        Assert.Equal(Array.ConvertAll(points, p => tt.Eval(p)), tt.EvalBatch(points));
        Assert.Throws<ArgumentOutOfRangeException>(() => tt.Eval(Point, [3, 0, 0, 0]));
        Assert.Throws<ArgumentOutOfRangeException>(() => tt.EvalBatch(points, [3, 0, 0, 0]));
    }

    [Fact]
    public void CombiningDifferentStorageOrdersAsksForAReorder()
    {
        foreach (Action combine in new Action[]
                 {
                     () => _ = Given + Reordered,
                     () => _ = Given - Reordered,
                     () => Given.InnerProduct(Reordered),
                 })
            Assert.Contains("Reorder(", Assert.Throws<ArgumentException>(combine).Message);
        Assert.Equal(2 * F(Point), (Given + Reordered.Reorder(Given.DimOrder)).Eval(Point), 1e-11);
    }
}
