namespace ChebyshevSharp.Tests;

public class GridRegressionTests
{
    [Theory]
    [InlineData(1e6)]
    [InlineData(1e-6)]
    public void AffineRescalingPreservesQuadraticAndSlope(double width)
    {
        var a = new ChebyshevApproximation((x, _) => Math.Pow(x[0] / width, 2),
            1, [[0, width]], [64]);
        a.Build(verbose: false);
        double[] point = [0.3 * width];
        Assert.Equal(0.09, a.Eval(point), 12);
        Assert.Equal(0.6, width * a.Eval(point, [1]), 9);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DeferredGridCanBeQueriedThenPopulated(bool supplyValues)
    {
        var a = new ChebyshevApproximation((x, _) => x[0], 1, [[0, 1]], [5], deferBuild: true);
        double[] nodes = a.GetEvaluationPoints();
        Assert.Equal(5, nodes.Length);
        if (supplyValues) a.SetOriginalFunctionValues(nodes);
        else a.Build(verbose: false);
        Assert.Equal(0.3, a.Eval([0.3]), 12);
    }

    [Fact]
    public void ReorderingPreservesDerivativeLimit()
    {
        var t = new ChebyshevTT(x => x.Sum(), 2, [[-1, 1], [-1, 1]], [4, 4], maxDerivativeOrder: 1);
        t.Build(verbose: false, seed: 0);
        Assert.Equal(1, t.Reorder([1, 0]).GetMaxDerivativeOrder());
    }

    [Fact]
    public void AdaptiveGridNeedsResolvedCountsBeforeQuery()
    {
        var a = new ChebyshevApproximation((x, _) => x[0], 1, [[0, 1]], errorThreshold: 1e-6);
        Assert.Throws<InvalidOperationException>(() => a.GetEvaluationPoints());
        a.Build(verbose: false);
        Assert.Equal(a.GetNumEvaluationPoints(), a.GetEvaluationPoints().Length);
    }
}
