using static ChebyshevSharp.Internal.TensorTrainKernel;

namespace ChebyshevSharp.Tests;

public class ConvergenceTests
{
    [Theory]
    [InlineData(1, 1, 1)]
    [InlineData(1, 5, 3)]
    [InlineData(1e60, 5, 1, 0.85)]
    [InlineData(1e-60, 5, 3)]
    [InlineData(1e160, 5, 3)]
    public void FixedRankStopsAtTheExpectedProjection(double scale, int limit, int sweeps, double tolerance = 0.15)
    {
        // A = diag(2, 1). A full rank-one sweep multiplies the right direction
        // by AᵀA, so v = (4^k, 1) and the fit is A v vᵀ / (vᵀv).
        // Relative changes from the all-ones matrix are .7952, .2076, .0524.
        TtCore[] cores = [new(1, 2, 1, [scale, scale]), new(1, 2, 1, [1, 1])];
        AlsFixedRankSweep(cores, i => i[0] == i[1] ? scale * (2 - i[0]) : 0, [2, 2], tolerance, limit);
        double v = Math.Pow(4, sweeps);
        double[] numerators = [2 * v * v, 2 * v, v, 1];
        var actual = ReconstructDense(cores, [2, 2]);
        for (int i = 0; i < 4; i++)
            Assert.Equal(numerators[i] / (v * v + 1), actual[i] / scale, 11);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(1e-60)]
    [InlineData(1e160)]
    public void GridResidualUsesTheTargetScale(double scale)
    {
        // Both coordinates have zero mean. 1 + xy requires exactly two modes.
        var t = new ChebyshevTT(p => scale * (1 + p[0] * p[1]), 2,
            [[-1, 1], [-1, 1]], [4, 4], maxRank: 3, tolerance: 1e-8);
        t.Build(false, seed: 42, method: "als");
        Assert.Null(t.BuildWarning);
        Assert.Equal(2, t.TtRanks[1]);
        Assert.Equal(0.875, t.Eval([0.5, -0.25]) / scale, 10);
    }

    [Fact]
    public void CoefficientTailBudgetIsSharedAcrossAxes()
    {
        // Both T2 tails separately pass 1.0 but their sum is 1.25.
        var fit = new ChebyshevApproximation((p, _) => 1.5 * p[0] * p[0] + p[1] * p[1],
            2, [[-1, 1], [-1, 1]], errorThreshold: 1, maxN: 12);
        fit.Build(false);
        Assert.Equal(new[] { 6, 3 }, fit.NNodes);
        Assert.Equal(0.5, fit.ErrorEstimate(), 12);
    }

    private static double T3(double x) => Math.Round(x * (4 * x * x - 3), 12);

    [Theory]
    [InlineData(0.125)]
    [InlineData(1)]
    public void ReuseOnlyTheSelectedAxisSamples(double weight)
    {
        // Rounding makes the two residuals tie exactly when weight = 1.
        var fit = new ChebyshevApproximation((p, _) => T3(p[0]) - weight * T3(p[1]),
            2, [[-1, 1], [-1, 1]], errorThreshold: 1e-8, maxN: 12);
        fit.Build(false);
        Assert.Equal(new[] { 6, 6 }, fit.NNodes);
        Assert.Equal(1 + weight, fit.Eval([1, -1]), 9);
        // Initial grid, three pairs of validation grids and two irregular probes.
        Assert.Equal(9 + 36 + 72 + 144 + 2, fit.NEvaluations);
    }

    private static double T24(double x) => Math.Cos(24 * Math.Acos(Math.Clamp(x, -1, 1)));

    [Theory]
    [InlineData("one axis", 1)]
    [InlineData("product", 2)]
    [InlineData("zero at first probe", 1)]
    public void AliasedModesAreNotAccepted(string kind, int dim)
    {
        // T24 equals 1 at every root of T3 and T6, so both grids see a constant.
        double F(double[] x) => kind switch
        {
            "product" => T24(x[0]) * T24(x[1]),
            "zero at first probe" => (x[0] + 0.357998918959666) * (T24(x[0]) - 1),
            _ => T24(x[0]),
        };
        var fit = new ChebyshevApproximation((p, _) => F(p.Select(a => (a - 4) / 2).ToArray()), dim,
            Enumerable.Repeat(new[] { 2.0, 6.0 }, dim).ToArray(), errorThreshold: 1e-6, maxN: 48);
        fit.Build(false);
        foreach (double x in new[] { -0.9, 0.1, 0.55 })
            Assert.Equal(F([x, x]), fit.Eval(Enumerable.Repeat(4 + 2 * x, dim).ToArray()), 1e-5);
    }

    [Fact]
    public void MixedProbeRefinesTheSmallerGridFirst()
    {
        var samples = new List<double[]>();
        double F(double[] p, object? _)
        {
            Assert.All(p, x => Assert.InRange(x, 2.0, 6.0));
            samples.Add(p);
            double x = (p[0] - 4) / 2, y = (p[1] - 4) / 2;
            return x * x + (2 * Math.Pow(T3(x), 2) - 1) * T3(y);
        }
        // x² first forces 6 x 3. T6(x) T3(y) vanishes on both axis probes.
        var fit = new ChebyshevApproximation(F, 2, [[2, 6], [2, 6]], errorThreshold: 1e-8, maxN: 12);
        fit.Build(false);
        Assert.Equal(2, fit.Eval([6, 6]), 9);
        int probe = samples.FindIndex(p =>
            Math.Abs(p[0] - (4 - 2 * 0.357998918959666)) < 1e-9 && Math.Abs(p[1] - (4 + 2 * 0.036785641195074)) < 1e-9);
        Assert.True(probe >= 0);
        var next = samples.Skip(probe + 1).Take(36);
        Assert.Equal(6, next.Select(p => p[1]).Distinct().Count());
    }

    [Fact]
    public void RankOneStopsOnlyAfterMeetingTheGridBudget()
    {
        // On these four points the singular values are 1 and .2.
        // The best rank-one relative error is 1/sqrt(26), just below .21.
        double[][] grid = [[0, 1], [0, 1]];
        double[] target = [1, 0, 0, 0.2];
        foreach (int seed in new[] { 0, 1, 2, 3 })
        {
            var (cores, calls, capped) = AlsAdaptiveRank(p => target[(int)(2 * p[0] + p[1])],
                grid, 2, 0.21, seed);
            Assert.Equal(4, calls);
            Assert.False(capped);
            Assert.Equal(1, cores[0].RRight);
            var data = ReconstructDense(cores, [2, 2]);
            double error = Math.Sqrt(data.Zip(target, (x, y) => (x - y) * (x - y)).Sum() / 1.04);
            Assert.InRange(error, 1 / Math.Sqrt(26) - 1e-12, 0.21);
        }
    }

    [Fact]
    public void ZeroTargetIsAlreadyExactAtRankOne()
    {
        var (cores, _, capped) = AlsAdaptiveRank(_ => 0, [[0, 1], [0, 1]], 1, 1e-8, 42);
        Assert.False(capped);
        Assert.Equal(0, GridResidual(cores, new double[4], [2, 2]));
    }

    [Fact]
    public void ValidationAcceptsAnExactThresholdHit()
    {
        // All initial roots are inside the central band. The next grid sees a unit step.
        var fit = new ChebyshevApproximation((p, _) => Math.Abs(p[0]) > 0.9 ? 1 : 0,
            1, [[-1, 1]], errorThreshold: 1, maxN: 6);
        fit.Build(false);
        Assert.Equal(3, fit.NNodes[0]);
        Assert.Equal(1, fit.ErrorEstimate());
        Assert.Null(fit.BuildWarning);
    }

    [Fact]
    public void SeedSelectsAReproducibleRankOneProjection()
    {
        // The identity has two equal singular values. Either direction can
        // be optimal, but a fixed seed should reproduce the same projector.
        static double[] Project()
        {
            var (cores, _, capped) = AlsAdaptiveRank(p => p[0] == p[1] ? 1 : 0,
                [[0, 1], [0, 1]], 1, 1e-8, 17);
            Assert.True(capped);
            return ReconstructDense(cores, [2, 2]);
        }
        var fit = Project();
        Assert.Equal(1, fit[0] + fit[3], 12);
        Assert.Equal(fit[1], fit[2], 12);
        Assert.Equal(fit, Project());
    }

    [Fact]
    public void ReverseSweepRevisitsTheMiddleFactor()
    {
        // Only entries 000 and 111 are nonzero, with values 2 and 1.
        // Each update sets its direction ratio to twice the other two ratios'
        // product. Starting at (1,1,1), forward gives (2,4,16), reverse (2048,64,16).
        TtCore[] cores = [new(1, 2, 1, [1, 1]), new(1, 2, 1, [1, 1]), new(1, 2, 1, [1, 1])];
        AlsFixedRankSweep(cores, i => i[0] == i[1] && i[1] == i[2] ? 2 - i[0] : 0,
            [2, 2, 2], 1e-8, 1);
        var actual = ReconstructDense(cores, [2, 2, 2]);
        int flat = 0;
        foreach (double x in new[] { 2048, 1 })
            foreach (double y in new[] { 64, 1 })
                foreach (double z in new[] { 16, 1 })
                    Assert.Equal(x * y * z / ((64 * 64 + 1) * (16 * 16 + 1)), actual[flat++], 11);
    }

    [Fact]
    public void ExactAxisThresholdStillChecksTheInteraction()
    {
        // At three roots the fit is zero. The first axis reaches the threshold
        // exactly, while only an irregular probe sees the larger interaction.
        var fit = new ChebyshevApproximation((p, _) =>
            Math.Abs(p[0] + 0.358) < 0.1 && Math.Abs(p[1] - 0.037) < 0.1 ? 3 :
            Math.Abs(p[0]) > 0.9 ? 1 : 0, 2, [[-1, 1], [-1, 1]], errorThreshold: 1, maxN: 3);
        fit.Build(false);
        Assert.Equal(3, fit.ErrorEstimate());
        Assert.NotNull(fit.BuildWarning);
    }

    [Fact]
    public void NonzeroFitCannotMeetARelativeToleranceAgainstZero()
    {
        TtCore[] cores = [new(1, 2, 1, [1e-60, 0])];
        Assert.Equal(double.PositiveInfinity, GridResidual(cores, [0, 0], [2]));
    }

    [Fact]
    public void ExactTailThresholdAllowsValidationWithoutGrowth()
    {
        static double Square(double[] p, object? _) => p[0] * p[0];
        // T2 has coefficient 1/2. Use the measured last bit to exercise equality.
        var fixedGrid = new ChebyshevApproximation(Square, 1, [[-1, 1]], [3]);
        fixedGrid.Build(false);
        Assert.Equal(0.5, fixedGrid.ErrorEstimate(), 12);
        var fit = new ChebyshevApproximation(Square, 1, [[-1, 1]],
            errorThreshold: fixedGrid.ErrorEstimate(), maxN: 6);
        fit.Build(false);
        Assert.Equal(3, fit.NNodes[0]);
        Assert.Equal(3 + 6 + 2, fit.NEvaluations);
    }
}
