using ChebyshevSharp.Tests.Helpers;

namespace ChebyshevSharp.Tests;

public class CoefficientTransformTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(34)]
    [InlineData(50)]
    [InlineData(63)]
    [InlineData(64)]
    [InlineData(65)]
    public void ChebyshevCoefficients1D_MatchesDirectDctIIFormula(int n)
    {
        double[] values = new double[n];
        for (int i = 0; i < n; i++)
        {
            double t = i + 1.0;
            values[i] = Math.Sin(0.37 * t)
                + 0.25 * Math.Cos(1.91 * t)
                + (i % 2 == 0 ? 0.1 : -0.2) * t / n;
        }

        double[] expected = DirectTypeIRootCoefficients(values);
        double[] actual = ChebyshevApproximation.ChebyshevCoefficients1D(values);

        Assert.Equal(expected.Length, actual.Length);
        for (int k = 0; k < n; k++)
        {
            TestFixtures.AssertClose(expected[k], actual[k], rtol: 5e-12, atol: 5e-12);
        }
    }

    [Fact]
    public void ErrorEstimate_LargeOrder_1D()
    {
        // Use 64 nodes to trigger FFT path (n > 32)
        double F(double[] x) => Math.Sin(x[0]);

        var cheb = new ChebyshevApproximation(
            F, new[] { new[] { -1.0, 1.0 } }, new[] { 64 });
        cheb.Build();

        double err = cheb.ErrorEstimate();
        // sin(x) with 64 nodes should have near-machine-precision error
        Assert.True(err < 1e-14, $"Error estimate {err:E2} too large for 64 nodes on sin(x)");
    }

    [Fact]
    public void ErrorEstimate_LargeOrder_IsReasonable()
    {
        // Build with 33 nodes (just above FFT threshold of 32) and verify error estimate
        // is both positive and small for a smooth function
        double F(double[] x) => Math.Exp(-x[0] * x[0]);

        var cheb = new ChebyshevApproximation(
            F, new[] { new[] { -3.0, 3.0 } }, new[] { 33 });
        cheb.Build();

        double err = cheb.ErrorEstimate();
        Assert.True(err > 0, "Error estimate should be positive");
        Assert.True(err < 1e-6, $"Error estimate {err:E2} too large for 33 nodes on exp(-x²)");

        // Also verify actual interpolation accuracy is good
        double actual = cheb.Eval(new[] { 1.5 }, new[] { 0 });
        double expected = Math.Exp(-1.5 * 1.5);
        Assert.True(Math.Abs(actual - expected) < 1e-8,
            $"Interpolation error too large: expected {expected:E10}, got {actual:E10}");
    }

    [Fact]
    public void ErrorEstimate_LargeOrder_2D()
    {
        // 2D with one dimension > 32 nodes
        double F(double[] x) => Math.Sin(x[0]) * Math.Cos(x[1]);

        var cheb = new ChebyshevApproximation(
            F, new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } }, new[] { 40, 10 });
        cheb.Build();

        double err = cheb.ErrorEstimate();
        // cos(x) with 10 nodes misses a term of size 5e-10; the last one kept is 2e-7.
        Assert.InRange(err, 5e-10, 1e-6);
    }

    [Fact]
    public void FromValues_LargeOrder_ErrorEstimate()
    {
        // FromValues with n=50 triggers FFT path in ErrorEstimate
        var info = ChebyshevApproximation.Nodes(
            new[] { new[] { 0.0, Math.PI } }, new[] { 50 });

        double[] values = new double[info.FullGrid.Length];
        for (int i = 0; i < info.FullGrid.Length; i++)
            values[i] = Math.Sin(info.FullGrid[i][0]);

        var cheb = ChebyshevApproximation.FromValues(
            values, new[] { new[] { 0.0, Math.PI } }, new[] { 50 });

        double err = cheb.ErrorEstimate();
        Assert.True(err < 1e-14, $"Error estimate {err:E2} too large for 50 nodes on sin(x)");
    }

    private static double[] DirectTypeIRootCoefficients(double[] values)
    {
        int n = values.Length;
        double[] coeffs = new double[n];

        for (int k = 0; k < n; k++)
        {
            double sum = 0.0;
            for (int j = 0; j < n; j++)
            {
                double reversedValue = values[n - 1 - j];
                sum += reversedValue * Math.Cos(Math.PI * k * (2 * j + 1) / (2.0 * n));
            }

            coeffs[k] = sum * 2.0 / n;
        }

        coeffs[0] /= 2.0;
        return coeffs;
    }
}
