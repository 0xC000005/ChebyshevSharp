using Xunit;
using ChebyshevSharp;

namespace ChebyshevSharp.Tests;

public class TtBuildValidationTests
{
    [Theory]
    [InlineData("cross")]
    [InlineData("svd")]
    public void Build_rejects_non_finite_function_values(string method)
    {
        var tt = new ChebyshevTT(
            _ => double.NaN,
            domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            nNodes: new[] { 3, 3 },
            maxRank: 2);

        var ex = Assert.Throws<ArgumentException>(() =>
            tt.Build(seed: 42, method: method));

        Assert.Equal("function", ex.ParamName);
        Assert.Contains("non-finite", ex.Message);
        Assert.False(tt.Built);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(4)]
    public void DefaultTtAxesRequireOneBoundPerDimension(int count)
    {
        var tt = new ChebyshevTT(x => x[0] + x[1], [[0, 1], [0, 1], [0, 1]], [4, 4, 4]);
        tt.Build(method: "svd");
        var bounds = Enumerable.Repeat((0.0, 1.0), count).ToArray();
        var ex = Assert.Throws<ArgumentException>(() => tt.Integrate(bounds));
        Assert.Contains($"bounds length {count} != dims length 3", ex.Message);
    }
}
