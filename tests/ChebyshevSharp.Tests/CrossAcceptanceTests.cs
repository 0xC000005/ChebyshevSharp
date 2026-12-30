namespace ChebyshevSharp.Tests;

public class CrossAcceptanceTests
{
    [Theory]
    [InlineData(3, 6)]
    [InlineData(6, 9)]
    public void OppositeColumnsDoNotHideRankTwo(int n, int seed)
    {
        // Opposite y nodes give the same column. Other columns reveal rank two.
        var tt = new ChebyshevTT(x => x[0] + x[1] * x[1], 2,
            [[-1, 1], [-1, 1]], [n, n], maxRank: 2);
        tt.Build(verbose: false, seed: seed);
        Assert.Equal(0.84, tt.Eval([0.2, 0.8]), 12);
    }

    [Fact]
    public void SmallImprovementThatMeetsToleranceIsKept()
    {
        static double F(double[] x) => x.Sum() + 0.1 * x[0] * x[1] * x[2]
            + 0.03 * x[1] * x[1] + 0.01 * x[0] * x[0] * x[2] * x[2];
        const double tolerance = 0.00175;
        var tt = new ChebyshevTT(F, 3, [[-1, 1], [-1, 1], [-1, 1]], [4, 4, 4],
            maxRank: 2, maxSweeps: 1, tolerance: tolerance);
        tt.Build(verbose: false, seed: 5);
        double[] nodes = Enumerable.Range(0, 4).Select(i => Math.Cos((2 * i + 1) * Math.PI / 8)).ToArray();
        double error = 0, norm = 0;
        foreach (double a in nodes)
            foreach (double b in nodes)
                foreach (double c in nodes)
                {
                    double[] p = [a, b, c];
                    error += Math.Pow(tt.Eval(p) - F(p), 2);
                    norm += F(p) * F(p);
                }
        Assert.True(Math.Sqrt(error / norm) < tolerance);
    }
}
