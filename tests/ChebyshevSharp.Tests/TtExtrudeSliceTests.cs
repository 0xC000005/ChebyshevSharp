using System;
using Xunit;
using ChebyshevSharp;
using ChebyshevSharp.Tests.Helpers;

namespace ChebyshevSharp.Tests;

// Port of ref/PyChebyshev/tests/test_v018_tt_parity.py classes
// TestTTToDense + TestTTExtrude + TestTTSlice (PyChebyshev v0.18.0).
// Tests added in Phase 2 Task 8.
public class TtExtrudeSliceTests
{
}

public class ToDenseTests
{
    [Fact]
    public void Test_to_dense_returns_array_with_product_size()
    {
        var tt = new ChebyshevTT(p => p[0] * p[1],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 4, 4 });
        tt.Build();
        double[] dense = tt.ToDense();
        Assert.Equal(16, dense.Length);
    }

    [Fact]
    public void Test_to_dense_shape_matches_n_nodes()
    {
        var tt = new ChebyshevTT(p => p[0] + p[1] + p[2],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 4, 5, 6 });
        tt.Build();
        double[] dense = tt.ToDense();
        Assert.Equal(120, dense.Length);
    }

    [Fact]
    public void Test_to_dense_values_match_eval_at_nodes()
    {
        int n = 5;
        var tt = new ChebyshevTT(p => Math.Sin(p[0]) + Math.Cos(p[1]),
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { n, n });
        tt.Build();
        double[] dense = tt.ToDense();
        var (nodes, _) = ChebyshevTT.Nodes(new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { n, n });
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                double expected = tt.Eval(new[] { nodes[0][i], nodes[1][j] });
                TestFixtures.AssertClose(expected, dense[i * n + j], atol: 1e-10);
            }
    }

    [Fact]
    public void Test_to_dense_round_trip_via_from_values()
    {
        var ttA = new ChebyshevTT(p => p[0] * Math.Sin(p[1]),
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 8, 8 });
        ttA.Build();
        double[] dense = ttA.ToDense();
        var ttB = ChebyshevTT.FromValues(dense,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 8, 8 });
        double[] xTest = { 0.3, -0.4 };
        TestFixtures.AssertClose(ttA.Eval(xTest), ttB.Eval(xTest), atol: 1e-8);
    }

    [Fact]
    public void Test_to_dense_constant_function()
    {
        var tt = new ChebyshevTT(p => 3.0,
            new[] { new[] { 0.0, 1.0 }, new[] { 0.0, 1.0 } }, new[] { 4, 4 });
        tt.Build();
        double[] dense = tt.ToDense();
        foreach (double v in dense)
            TestFixtures.AssertClose(3.0, v, atol: 1e-10);
    }

    [Fact]
    public void Test_to_dense_overflow_guard()
    {
        // 9 dims, 80 nodes each = 80^9 elements * 8 bytes >> int.MaxValue.
        var tt = new ChebyshevTT(p => p[0],
            Enumerable.Repeat(new[] { -1.0, 1.0 }, 9).ToArray(),
            Enumerable.Repeat(80, 9).ToArray());
        tt.Build();
        Assert.Throws<OverflowException>(() => tt.ToDense());
    }
}

public class ExtrudeTests
{
    [Fact]
    public void Test_extrude_returns_tt_with_new_dim()
    {
        var tt = new ChebyshevTT(p => p[0] * p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 5 });
        tt.Build();
        var result = tt.Extrude((1, [0.0, 1.0], 4));
        Assert.Equal(2, result.NumDimensions);
    }

    [Fact]
    public void Test_extrude_preserves_eval_at_existing_dims()
    {
        var tt = new ChebyshevTT(p => Math.Sin(p[0]),
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 });
        tt.Build();
        var result = tt.Extrude((1, [0.0, 1.0], 5));
        // Result(x, y) should equal sin(x) for any y.
        double[] xs = { -0.5, 0.0, 0.3 };
        double[] ys = { 0.1, 0.5, 0.9 };
        foreach (double x in xs)
            foreach (double y in ys)
                TestFixtures.AssertClose(Math.Sin(x), result.Eval(new[] { x, y }), atol: 1e-6);
    }

    [Fact]
    public void Test_extrude_constant_value()
    {
        var tt = new ChebyshevTT(p => 7.0, new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        tt.Build();
        var result = tt.Extrude((1, [0.0, 5.0], 4));
        TestFixtures.AssertClose(7.0, result.Eval(new[] { 0.5, 2.5 }), atol: 1e-10);
    }

    [Fact]
    public void Test_extrude_validates_dim_idx()
    {
        var tt = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        tt.Build();
        var ex = Assert.Throws<ArgumentException>(() =>
            tt.Extrude((5, [0.0, 1.0], 4)));
        Assert.Contains("out of range", ex.Message);
    }

    [Fact]
    public void Test_extrude_validates_domain_order()
    {
        var tt = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        tt.Build();
        Assert.Throws<ArgumentException>(() =>
            tt.Extrude((1, [1.0, 0.0], 4)));
    }

    [Fact]
    public void Test_extrude_validates_finite_domain()
    {
        var tt = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        tt.Build();
        var loEx = Assert.Throws<ArgumentException>(() =>
            tt.Extrude((1, [double.NaN, 1.0], 4)));
        Assert.Contains("finite", loEx.Message);

        var hiEx = Assert.Throws<ArgumentException>(() =>
            tt.Extrude((1, [0.0, double.PositiveInfinity], 4)));
        Assert.Contains("finite", hiEx.Message);
    }

    [Fact]
    public void Test_extrude_validates_nn_minimum()
    {
        var tt = new ChebyshevTT(p => p[0], new[] { new[] { -1.0, 1.0 } }, new[] { 4 });
        tt.Build();
        Assert.Throws<ArgumentException>(() =>
            tt.Extrude((1, [0.0, 1.0], 1)));
    }
}

public class SliceTests
{
    [Fact]
    public void Test_slice_returns_lower_dim_tt()
    {
        var tt = new ChebyshevTT(p => p[0] + p[1],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 6, 6 });
        tt.Build();
        var result = tt.Slice((0, 0.5));
        Assert.Equal(1, result.NumDimensions);
    }

    [Fact]
    public void Test_slice_at_node_uses_fast_path()
    {
        int n = 6;
        var domain = new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } };
        var tt = new ChebyshevTT(p => Math.Sin(p[0]) * Math.Cos(p[1]), domain, new[] { n, n });
        tt.Build();
        var (nodes, _) = ChebyshevTT.Nodes(domain, new[] { n, n });
        var result = tt.Slice((0, nodes[0][2]));
        foreach (double y in new[] { -0.5, 0.0, 0.5 })
            TestFixtures.AssertClose(
                tt.Eval(new[] { nodes[0][2], y }),
                result.Eval(new[] { y }),
                atol: 1e-10);
    }

    [Fact]
    public void Test_slice_at_interior_value_matches_eval()
    {
        var tt = new ChebyshevTT(p => Math.Sin(p[0]) + Math.Cos(p[1]),
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 10, 10 });
        tt.Build();
        var result = tt.Slice((1, 0.3));
        foreach (double x in new[] { -0.5, 0.0, 0.4 })
            TestFixtures.AssertClose(
                Math.Sin(x) + Math.Cos(0.3),
                result.Eval(new[] { x }),
                atol: 1e-6);
    }

    [Fact]
    public void Test_slice_endpoint_dim_left()
    {
        var tt = new ChebyshevTT(p => p[0] * p[1],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 4, 6 });
        tt.Build();
        var result = tt.Slice((0, 0.5));
        TestFixtures.AssertClose(0.3, result.Eval(new[] { 0.6 }), atol: 1e-8);
    }

    [Fact]
    public void Test_slice_endpoint_dim_right()
    {
        var tt = new ChebyshevTT(p => p[0] * p[1],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 6, 4 });
        tt.Build();
        var result = tt.Slice((1, 0.5));
        TestFixtures.AssertClose(0.15, result.Eval(new[] { 0.3 }), atol: 1e-8);
    }

    [Fact]
    public void Test_slice_validates_value_within_domain()
    {
        var tt = new ChebyshevTT(p => p[0] * p[1],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 4, 4 });
        tt.Build();
        var ex = Assert.Throws<ArgumentException>(() => tt.Slice((0, 5.0)));
        Assert.Contains("outside domain", ex.Message);
    }

    [Fact]
    public void Test_slice_validates_finite_value()
    {
        var tt = new ChebyshevTT(p => p[0],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 4, 4 });
        tt.Build();
        var ex = Assert.Throws<ArgumentException>(() => tt.Slice((0, double.NaN)));
        Assert.Contains("finite", ex.Message);
    }

    [Fact]
    public void Test_slice_validates_dim_idx()
    {
        var tt = new ChebyshevTT(p => p[0] * p[1],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 4, 4 });
        tt.Build();
        var ex = Assert.Throws<ArgumentException>(() => tt.Slice((5, 0.0)));
        Assert.Contains("out of range", ex.Message);
    }

    [Fact]
    public void Test_slice_then_to_dense()
    {
        var tt = new ChebyshevTT(p => p[0] * p[1],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 5, 5 });
        tt.Build();
        var sliced = tt.Slice((0, 0.5));
        double[] dense = sliced.ToDense();
        Assert.Equal(5, dense.Length);
    }

    [Fact]
    public void Test_slice_1d_tt_throws()
    {
        // Slicing a 1D TT would produce a 0D result — explicitly disallowed.
        var tt = new ChebyshevTT(p => p[0] * p[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 5 },
            tolerance: 1e-4, maxRank: 3);
        tt.Build();
        var ex = Assert.Throws<ArgumentException>(() => tt.Slice((0, 0.5)));
        Assert.Contains("Cannot slice all 1 dimensions", ex.Message);
    }
}
