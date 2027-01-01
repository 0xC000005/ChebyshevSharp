using ChebyshevSharp.Tests.Helpers;

namespace ChebyshevSharp.Tests;

public class SplineSliceTests
{
    [Fact]
    public void Slice_NonFiniteValue_Raises()
    {
        var sp = new ChebyshevSpline(
            x => Math.Abs(x[0]) + x[1],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 11, 11 },
            new[] { new[] { 0.0 }, Array.Empty<double>() });
        sp.Build();

        var ex = Assert.Throws<ArgumentException>(() =>
            sp.Slice((1, double.NaN)));
        Assert.Contains("finite", ex.Message);
    }

    [Fact]
    public void Slice_2D_Spline_AllDimsHaveKnots()
    {
        // 2D spline with knots on both dims, slice down to 1D
        var sp = new ChebyshevSpline(
            x => Math.Abs(x[0]) + Math.Abs(x[1]),
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 11, 11 },
            new[] { new[] { 0.0 }, new[] { 0.0 } });
        sp.Build();

        // Slice dim 1 at 0.5
        var sp1d = sp.Slice((1, 0.5));
        Assert.Equal(1, sp1d.NumDimensions);

        double val = sp1d.Eval(new[] { 0.3 }, new[] { 0 });
        double expected = Math.Abs(0.3) + Math.Abs(0.5);
        TestFixtures.AssertClose(expected, val, rtol: 1e-10);
    }

    [Fact]
    public void Slice_2D_Spline_ReduceToAllSliced()
    {
        // 2D spline, slice both dims — should exercise the "all dims being sliced" path
        var sp = new ChebyshevSpline(
            x => Math.Abs(x[0]) * x[1],
            new[] { new[] { -1.0, 1.0 }, new[] { 0.0, 2.0 } },
            new[] { 11, 11 },
            new[] { new[] { 0.0 }, Array.Empty<double>() });
        sp.Build();

        // This should fail because slicing all dims produces 0D
        Assert.Throws<ArgumentException>(() => sp.Slice((0, 0.5), (1, 1.0)));
    }

    [Fact]
    public void Slice_2DSpline_BothDimsKnotted_SliceDim0()
    {
        // 2D spline with 2x2 pieces, slice dim 0
        var sp = new ChebyshevSpline(
            x => Math.Abs(x[0]) + Math.Abs(x[1]),
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 11, 11 },
            new[] { new[] { 0.0 }, new[] { 0.0 } });
        sp.Build();

        // Slice dim 0 at -0.3 — the piece containing -0.3 is piece 0 ([-1, 0])
        var sp1d = sp.Slice((0, -0.3));
        Assert.Equal(1, sp1d.NumDimensions);

        double val = sp1d.Eval(new[] { 0.7 }, new[] { 0 });
        double expected = Math.Abs(-0.3) + Math.Abs(0.7);
        TestFixtures.AssertClose(expected, val, rtol: 1e-10);
    }
}
