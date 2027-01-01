namespace ChebyshevSharp.Tests;

[Collection("ConsoleCapture")]
public class SilentBuildTests
{
    [Fact]
    public void BuildsPrintNothing()
    {
        static double F(double[] x, object? _) => Math.Exp(x[0]) + Math.Abs(x[1]);
        static double G(double[] x) => F(x, null);
        double[][] square = [[-1, 1], [-1, 1]];
        TextWriter original = Console.Out;
        using var output = new StringWriter();
        Console.SetOut(output);
        try
        {
            new ChebyshevApproximation(F, 2, square, [4, 5]).Build();
            new ChebyshevApproximation(F, 2, square, errorThreshold: 1e-3, maxN: 8).Build();
            new ChebyshevSpline(F, 2, square, [4, 5], [[], [0]]).Build();
            new ChebyshevSlider(F, 2, square, [4, 5], [[0], [1]], [0, 0]).Build();
            new ChebyshevTT(G, 2, square, [4, 5]).Build();
            new ChebyshevTT(G, 2, square, [4, 5]).Build(method: "svd");
            ChebyshevSpline.AutoKnots(F, 2, square, [4, 5]);
            ChebyshevTT.WithAutoOrder(G, 2, square, [4, 5]);
        }
        finally
        {
            Console.SetOut(original);
        }
        Assert.Equal("", output.ToString());
    }
}
