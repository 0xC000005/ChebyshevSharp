using ChebyshevSharp.Tests.Helpers;

namespace ChebyshevSharp.Tests;

public class ExtrudeSliceValidationTests
{
    [Fact]
    public void Extrude_NullParamsArray_Raises()
    {
        var cheb = new ChebyshevApproximation(
            x => x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 });
        cheb.Build();

        Assert.Throws<ArgumentNullException>(() => cheb.Extrude(null!));
    }

    [Fact]
    public void Slice_NullParamsArray_Raises()
    {
        var cheb = new ChebyshevApproximation(
            x => x[0] + x[1],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 10, 10 });
        cheb.Build();

        Assert.Throws<ArgumentNullException>(() => cheb.Slice(null!));
    }

    [Fact]
    public void Extrude_NullBounds_Raises()
    {
        var cheb = new ChebyshevApproximation(
            x => x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 });
        cheb.Build();

        var ex = Assert.Throws<ArgumentException>(() =>
            cheb.Extrude((1, null!, 5)));
        Assert.Contains("two bounds", ex.Message);
    }

    [Fact]
    public void Extrude_BoundsLengthNotTwo_Raises()
    {
        var cheb = new ChebyshevApproximation(
            x => x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 });
        cheb.Build();

        var ex = Assert.Throws<ArgumentException>(() =>
            cheb.Extrude((1, new[] { 0.0 }, 5)));
        Assert.Contains("two bounds", ex.Message);
    }

    [Fact]
    public void Extrude_NonFiniteBounds_Raises()
    {
        var cheb = new ChebyshevApproximation(
            x => x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 });
        cheb.Build();

        var loEx = Assert.Throws<ArgumentException>(() =>
            cheb.Extrude((1, new[] { double.NaN, 1.0 }, 5)));
        Assert.Contains("finite", loEx.Message);

        var hiEx = Assert.Throws<ArgumentException>(() =>
            cheb.Extrude((1, new[] { 0.0, double.PositiveInfinity }, 5)));
        Assert.Contains("finite", hiEx.Message);
    }

    [Fact]
    public void Slice_NonFiniteValue_Raises()
    {
        var cheb = new ChebyshevApproximation(
            x => x[0] + x[1],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 10, 10 });
        cheb.Build();

        var ex = Assert.Throws<ArgumentException>(() =>
            cheb.Slice((1, double.NaN)));
        Assert.Contains("finite", ex.Message);
    }

    [Fact]
    public void Extrude_BoundsLoGeHi_Raises()
    {
        var cheb = new ChebyshevApproximation(
            x => x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 });
        cheb.Build();

        Assert.Throws<ArgumentException>(() =>
            cheb.Extrude((1, new[] { 1.0, 0.0 }, 5)));
    }

    [Fact]
    public void Extrude_NNodesLessThan2_Raises()
    {
        var cheb = new ChebyshevApproximation(
            x => x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 });
        cheb.Build();

        Assert.Throws<ArgumentException>(() =>
            cheb.Extrude((1, new[] { 0.0, 1.0 }, 1)));
    }

    [Fact]
    public void Slice_DuplicateDimIndex_Raises()
    {
        var cheb = new ChebyshevApproximation(
            x => x[0] + x[1] + x[2],
            new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            new[] { 10, 10, 10 });
        cheb.Build();

        Assert.Throws<ArgumentException>(() =>
            cheb.Slice((0, 0.5), (0, 0.3)));
    }
}
