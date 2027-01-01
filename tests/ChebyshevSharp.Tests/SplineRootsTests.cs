using ChebyshevSharp.Tests.Helpers;

namespace ChebyshevSharp.Tests;

public class SplineRootsTests
{
    [Fact]
    public void Roots_NearKnotBoundary_Deduplicates()
    {
        // f(x) = x on [-1, 1] with knot at 0 — root at x=0 found by both pieces
        var sp = new ChebyshevSpline(
            x => x[0],
            new[] { new[] { -1.0, 1.0 } }, new[] { 11 },
            new[] { new[] { 0.0 } });
        sp.Build();

        double[] roots = sp.Roots();
        // Should find exactly one root at 0.0, not two
        Assert.Single(roots);
        TestFixtures.AssertClose(0.0, roots[0], atol: 1e-10);
    }

    [Fact]
    public void Roots_NoRoots_ReturnsEmpty()
    {
        // f(x) = x^2 + 1 on [-1, 1] — no real roots
        var sp = new ChebyshevSpline(
            x => x[0] * x[0] + 1.0,
            new[] { new[] { -1.0, 1.0 } }, new[] { 11 },
            new[] { new[] { 0.0 } });
        sp.Build();

        double[] roots = sp.Roots();
        Assert.Empty(roots);
    }

    [Fact]
    public void Roots_MultipleRoots_AcrossPieces()
    {
        // f(x) = sin(2πx) on [-1, 1] with knot at 0 — roots at -0.5, 0, 0.5
        var sp = new ChebyshevSpline(
            x => Math.Sin(2 * Math.PI * x[0]),
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });
        sp.Build();

        double[] roots = sp.Roots();
        // Interior roots at -0.5, 0.5 (at minimum); endpoints and knot root may or may not be found
        Assert.True(roots.Length >= 2, $"Expected at least 2 roots, got {roots.Length}");
        // Roots should be sorted and deduplicated (this exercises the Count > 1 dedup path)
        for (int i = 1; i < roots.Length; i++)
            Assert.True(roots[i] > roots[i - 1], "Roots should be sorted and deduplicated");
    }
}
