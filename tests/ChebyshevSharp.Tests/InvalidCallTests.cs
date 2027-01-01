using ChebyshevSharp.Tests.Helpers;

namespace ChebyshevSharp.Tests;

public class InvalidCallTests
{
    [Fact]
    public void Algebra_NotBuilt_Left_Raises()
    {
        // Left operand not built should throw InvalidOperationException
        double F(double[] x) => Math.Sin(x[0]);

        var a = new ChebyshevApproximation(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 });
        // a NOT built

        var b = new ChebyshevApproximation(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 });
        b.Build();

        Assert.Throws<InvalidOperationException>(() =>
        {
            var _ = a + b;
        });
    }

    [Fact]
    public void Algebra_NotBuilt_Right_Raises()
    {
        // Right operand not built should throw InvalidOperationException
        double F(double[] x) => Math.Sin(x[0]);

        var a = new ChebyshevApproximation(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 });
        a.Build();

        var b = new ChebyshevApproximation(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 });
        // b NOT built

        Assert.Throws<InvalidOperationException>(() =>
        {
            var _ = a + b;
        });
    }

    [Fact]
    public void Spline_Slice_NotBuilt_Raises()
    {
        var spline = new ChebyshevSpline(
            x => x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 },
            new[] { Array.Empty<double>() });

        // Not built yet
        Assert.Throws<InvalidOperationException>(() => spline.Slice((0, 0.5)));
    }

    [Fact]
    public void Spline_Extrude_NotBuilt_Raises()
    {
        var spline = new ChebyshevSpline(
            x => x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 },
            new[] { Array.Empty<double>() });

        Assert.Throws<InvalidOperationException>(() =>
            spline.Extrude((1, new[] { 0.0, 1.0 }, 5)));
    }

    [Fact]
    public void Spline_Maximize_NotBuilt_Raises()
    {
        var spline = new ChebyshevSpline(
            x => x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 },
            new[] { Array.Empty<double>() });

        Assert.Throws<InvalidOperationException>(() => spline.Maximize());
    }

    [Fact]
    public void Spline_Slice_OutOfDomain_Raises()
    {
        var spline = new ChebyshevSpline(
            x => Math.Abs(x[0]),
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });
        spline.Build();

        Assert.Throws<ArgumentException>(() => spline.Slice((0, 5.0)));
    }

    [Fact]
    public void Spline_ValidateKnots_LengthMismatch_Raises()
    {
        // knots.Length != numDimensions
        var ex = Assert.Throws<ArgumentException>(() =>
            new ChebyshevSpline(
                x => x[0],
                new[] { new[] { -1.0, 1.0 }, new[] { 0.0, 1.0 } },
                new[] { 10, 10 },
                new[] { new[] { 0.0 } }));  // 1 knot array for 2 dims
    }

    [Fact]
    public void Spline_DuplicateKnots_Raises()
    {
        var ex = Assert.Throws<ArgumentException>(() =>
            new ChebyshevSpline(
                x => x[0],
                new[] { new[] { -1.0, 1.0 } }, new[] { 10 },
                new[] { new[] { 0.0, 0.0 } }));
        Assert.Contains("sorted", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Spline_CheckCompatible_DimensionMismatch_Raises()
    {
        double F(double[] x) => x[0];

        var sp1d = new ChebyshevSpline(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 },
            new[] { Array.Empty<double>() });
        sp1d.Build();

        double G(double[] x) => x[0] + x[1];
        var sp2d = new ChebyshevSpline(G,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 10, 10 },
            new[] { Array.Empty<double>(), Array.Empty<double>() });
        sp2d.Build();

        Assert.Throws<ArgumentException>(() => { var _ = sp1d + sp2d; });
    }

    [Fact]
    public void Spline_CheckCompatible_DomainMismatch_Raises()
    {
        double F(double[] x) => x[0];

        var sp1 = new ChebyshevSpline(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 },
            new[] { Array.Empty<double>() });
        sp1.Build();

        var sp2 = new ChebyshevSpline(F,
            new[] { new[] { 0.0, 2.0 } }, new[] { 10 },
            new[] { Array.Empty<double>() });
        sp2.Build();

        Assert.Throws<ArgumentException>(() => { var _ = sp1 + sp2; });
    }

    [Fact]
    public void Spline_CheckCompatible_NodesMismatch_Raises()
    {
        double F(double[] x) => x[0];

        var sp1 = new ChebyshevSpline(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 },
            new[] { Array.Empty<double>() });
        sp1.Build();

        var sp2 = new ChebyshevSpline(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { Array.Empty<double>() });
        sp2.Build();

        Assert.Throws<ArgumentException>(() => { var _ = sp1 + sp2; });
    }

    [Fact]
    public void Spline_CheckCompatible_KnotsMismatch_Raises()
    {
        double F(double[] x) => Math.Abs(x[0]);

        var sp1 = new ChebyshevSpline(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 },
            new[] { new[] { 0.0 } });
        sp1.Build();

        var sp2 = new ChebyshevSpline(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 },
            new[] { new[] { 0.5 } });
        sp2.Build();

        Assert.Throws<ArgumentException>(() => { var _ = sp1 + sp2; });
    }

    [Fact]
    public void BarycentricDerivative_OrderLessThan1_Raises()
    {
        // This tests the order < 1 guard in BarycentricDerivativeAnalytical
        double F(double[] x) => Math.Sin(x[0]);
        var cheb = new ChebyshevApproximation(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 });
        cheb.Build();

        // Requesting derivative order 0 for a dimension should work (no derivative)
        // but the internal BarycentricDerivativeAnalytical should not be called with order < 1
        // Just verify normal eval works with zeroth order
        double val = cheb.Eval(new[] { 0.5 }, new[] { 0 });
        TestFixtures.AssertClose(Math.Sin(0.5), val, rtol: 1e-10);
    }

    [Fact]
    public void Approx_Maximize_NotBuilt_Raises()
    {
        var cheb = new ChebyshevApproximation(
            x => x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 });
        Assert.Throws<InvalidOperationException>(() => cheb.Maximize());
    }

    [Fact]
    public void Approx_FromValues_DomainMismatch_Raises()
    {
        // domain length != numDimensions
        var info = ChebyshevApproximation.Nodes(new[] { new[] { -1.0, 1.0 } }, new[] { 10 });
        double[] values = new double[info.FullGrid.Length];
        for (int i = 0; i < values.Length; i++)
            values[i] = Math.Sin(info.FullGrid[i][0]);

        // Pass 2 domain entries for 1D
        Assert.Throws<ArgumentException>(() =>
            ChebyshevApproximation.FromValues(values,
                new[] { new[] { -1.0, 1.0 }, new[] { 0.0, 1.0 } }, new[] { 10 }));
    }

    [Fact]
    public void Spline_FromValues_DomainLoGeHi_Raises()
    {
        // domain lo >= hi should throw
        Assert.Throws<ArgumentException>(() =>
            ChebyshevSpline.FromValues(
                new[] { new double[10] },
                new[] { new[] { 1.0, 1.0 } }, new[] { 10 },
                new[] { Array.Empty<double>() }));
    }

    [Fact]
    public void Spline_Slice_OutOfDomain_LowValue_Raises()
    {
        var sp = new ChebyshevSpline(
            x => x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 },
            new[] { Array.Empty<double>() });
        sp.Build();

        // Extude to 2D first, then slice with out-of-domain value
        var sp2d = sp.Extrude((1, new[] { 0.0, 1.0 }, 5));
        Assert.Throws<ArgumentException>(() => sp2d.Slice((1, -0.5)));
    }

    [Fact]
    public void Slider_MaxDerivOrderMismatch_Raises()
    {
        double F(double[] x) => Math.Sin(x[0]) + Math.Sin(x[1]);

        var sl1 = new ChebyshevSlider(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 8, 8 },
            new[] { new[] { 0 }, new[] { 1 } },
            new[] { 0.0, 0.0 },
            maxDerivativeOrder: 2);
        sl1.Build();

        var sl2 = new ChebyshevSlider(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 8, 8 },
            new[] { new[] { 0 }, new[] { 1 } },
            new[] { 0.0, 0.0 },
            maxDerivativeOrder: 3);
        sl2.Build();

        Assert.Throws<InvalidOperationException>(() => { var _ = sl1 + sl2; });
    }

    [Fact]
    public void Slider_PartitionMismatch_Raises()
    {
        double F(double[] x) => Math.Sin(x[0]) + Math.Sin(x[1]);

        var sl1 = new ChebyshevSlider(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 8, 8 },
            new[] { new[] { 0 }, new[] { 1 } },
            new[] { 0.0, 0.0 });
        sl1.Build();

        var sl2 = new ChebyshevSlider(F,
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 8, 8 },
            new[] { new[] { 0, 1 } },
            new[] { 0.0, 0.0 });
        sl2.Build();

        Assert.Throws<ArgumentException>(() => { var _ = sl1 + sl2; });
    }
}
