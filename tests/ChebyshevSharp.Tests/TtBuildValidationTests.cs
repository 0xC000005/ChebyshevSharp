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
            numDimensions: 2,
            domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            nNodes: new[] { 3, 3 },
            maxRank: 2);

        var ex = Assert.Throws<ArgumentException>(() =>
            tt.Build(verbose: false, seed: 42, method: method));

        Assert.Equal("function", ex.ParamName);
        Assert.Contains("non-finite", ex.Message);
        Assert.False(tt.IsConstructionFinished());
    }
}
