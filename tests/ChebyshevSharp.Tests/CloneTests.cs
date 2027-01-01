using ChebyshevSharp.Internal;
// tests/ChebyshevSharp.Tests/CloneTests.cs
using System.Linq;
using System.Reflection;
using ChebyshevSharp.Tests.Helpers;
using Xunit;

namespace ChebyshevSharp.Tests;

public class CloneTests
{
    [Fact]
    public void Approx_Clone_returns_typed_copy_with_function_null()
    {
        var src = new ChebyshevApproximation(
            p => p[0] + p[1],
            domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            nNodes: new[] { 5, 5 });
        src.Build();
        src.Descriptor = "source";

        ChebyshevApproximation copy = src.Clone();

        Assert.Null(copy.Function);
        Assert.Equal("source", copy.Descriptor);
        Assert.Equal("clone", copy.GetConstructorType());

        double[] pt = { 0.3, 0.5 };
        int[] noDerivative = { 0, 0 };
        Assert.Equal(src.Eval(pt, noDerivative), copy.Eval(pt, noDerivative), precision: 12);

        copy.Descriptor = "clone-only";
        Assert.Equal("source", src.Descriptor);
    }

    [Fact]
    public void Spline_Clone_returns_typed_copy_with_pieces_deep_copied()
    {
        var src = new ChebyshevSpline(
            p => p[0] + p[1],
            domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            nNodes: new[] { 5, 5 },
            knots: new[] { System.Array.Empty<double>(), System.Array.Empty<double>() });
        src.Build();

        ChebyshevSpline copy = src.Clone();
        Assert.Null(copy.Function);
        Assert.Equal("clone", copy.GetConstructorType());
        double[] pt = { 0.3, 0.5 };
        int[] noDerivative = { 0, 0 };
        Assert.Equal(src.Eval(pt, noDerivative), copy.Eval(pt, noDerivative), precision: 12);
    }

    [Fact]
    public void Slider_Clone_returns_typed_copy()
    {
        var src = new ChebyshevSlider(
            p => p[0] + p[1] + p[2],
            domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            nNodes: new[] { 5, 5, 5 },
            partition: new[] { new[] { 0 }, new[] { 1, 2 } },
            pivotPoint: new[] { 0.0, 0.0, 0.0 });
        src.Build();

        ChebyshevSlider copy = src.Clone();
        Assert.Null(copy.Function);
        Assert.Equal("clone", copy.GetConstructorType());
        double[] pt = { 0.3, 0.5, 0.2 };
        int[] noDerivative = { 0, 0, 0 };
        Assert.Equal(src.Eval(pt, noDerivative), copy.Eval(pt, noDerivative), precision: 12);
    }

    [Fact]
    public void Tt_Clone_returns_typed_copy()
    {
        var src = new ChebyshevTT(
            p => p[0] + p[1] + p[2],
            domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            nNodes: new[] { 5, 5, 5 });
        src.Build(seed: 42);

        ChebyshevTT copy = src.Clone();
        Assert.Equal("clone", copy.GetConstructorType());
        double[] pt = { 0.3, 0.5, 0.2 };
        Assert.Equal(src.Eval(pt), copy.Eval(pt), precision: 12);
    }

    [Fact]
    public void Tt_Clone_of_unbuilt_source_preserves_unbuilt_state()
    {
        var src = new ChebyshevTT(
            p => p[0] + p[1],
            domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            nNodes: new[] { 5, 5 });

        ChebyshevTT copy = src.Clone();

        Assert.Equal("clone", copy.GetConstructorType());
        Assert.False(copy.Built);
        Assert.Equal(new[] { 5, 5 }, copy.NNodes);
        Assert.Throws<InvalidOperationException>(() => copy.Eval(new[] { 0.0, 0.0 }));
        Assert.Throws<InvalidOperationException>(() => _ = copy.TtRanks);
        Assert.Throws<InvalidOperationException>(() =>
            copy.Save(Path.Combine(Path.GetTempPath(), Path.GetRandomFileName())));
        Assert.Throws<InvalidOperationException>(() => copy.Build());
    }

    [Fact]
    public void Approx_Clone_arrays_are_not_aliased_with_source()
    {
        // Reflection-based completeness audit. Walks every private field and
        // verifies that any array-typed value is reference-distinct between
        // src and clone. Catches future regressions where Clone forgets to
        // copy a newly-added mutable array.
        var src = new ChebyshevApproximation(
            p => p[0] + p[1],
            domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            nNodes: new[] { 5, 5 });
        src.Build();
        var copy = src.Clone();

        var fields = typeof(ChebyshevApproximation).GetFields(
            BindingFlags.NonPublic | BindingFlags.Instance);

        foreach (var f in fields)
        {
            var srcVal = f.GetValue(src);
            var copyVal = f.GetValue(copy);
            if (srcVal == null || copyVal == null) continue;
            if (srcVal is System.Array)
                Assert.False(ReferenceEquals(srcVal, copyVal),
                    $"Field {f.Name} is reference-aliased between src and clone");
        }
    }

    [Fact]
    public void Test_clone_preserves_dim_order_after_reorder()
    {
        // Clone at ChebyshevTT.cs:2123 copies _dimOrder. The _dimOrder branch
        // matters for clone-of-Reorder-result fidelity.
        static double F(double[] p) => Math.Sin(p[0]) + Math.Cos(p[1]) + p[2];
        var tt = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 8, 8, 8 }, maxRank: 8, maxSweeps: 5);
        tt.Build(seed: 42);
        var reord = tt.Reorder(new[] { 2, 0, 1 }, maxRank: 16, tolerance: 1e-12);
        var cloned = reord.Clone();
        Assert.Equal(reord.DimOrder, cloned.DimOrder);
        Assert.Equal(new[] { 2, 0, 1 }, cloned.DimOrder);
    }

    [Fact]
    public void Test_clone_preserves_derivative_id_registry()
    {
        // Clone at ChebyshevTT.cs:2125 (foreach _registeredDerivativeOrders) — covers
        // the registry-copy loop which is empty in most prior tests.
        static double F(double[] p) => Math.Sin(p[0]) * Math.Cos(p[1]);
        var tt = new ChebyshevTT(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 8, 8 }, maxRank: 5, maxSweeps: 3);
        tt.Build(seed: 42);
        int idValue = tt.GetDerivativeId(new[] { 0, 0 });
        int idDerivX = tt.GetDerivativeId(new[] { 1, 0 });

        var cloned = tt.Clone();
        // Cloned TT should evaluate via derivative-id with the same registered orders.
        var pt = new[] { 0.3, -0.4 };
        TestFixtures.AssertClose(tt.Eval(pt, idValue), cloned.Eval(pt, idValue), rtol: 1e-10, atol: 1e-10);
        TestFixtures.AssertClose(tt.Eval(pt, idDerivX), cloned.Eval(pt, idDerivX), rtol: 1e-3, atol: 1e-3);
    }
}
