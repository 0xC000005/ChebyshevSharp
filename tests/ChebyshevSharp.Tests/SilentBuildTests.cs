namespace ChebyshevSharp.Tests;

[Collection("ConsoleCapture")]
public class SilentBuildTests
{
    [Fact]
    public void BuildsPrintNothing()
    {
        static double F(double[] x) => Math.Exp(x[0]) + Math.Abs(x[1]);
        double[][] square = [[-1, 1], [-1, 1]];
        TextWriter original = Console.Out;
        using var output = new StringWriter();
        Console.SetOut(output);
        try
        {
            new ChebyshevApproximation(F, square, [4, 5]).Build();
            new ChebyshevApproximation(F, square, errorThreshold: 1e-3, maxN: 8).Build();
            new ChebyshevSpline(F, square, [4, 5], [[], [0]]).Build();
            new ChebyshevSlider(F, square, [4, 5], [[0], [1]], [0, 0]).Build();
            new ChebyshevTT(F, square, [4, 5]).Build();
            new ChebyshevTT(F, square, [4, 5]).Build(method: "svd");
            ChebyshevSpline.AutoKnots(F, square, [4, 5]);
            ChebyshevTT.WithAutoOrder(F, square, [4, 5]);
        }
        finally
        {
            Console.SetOut(original);
        }
        Assert.Equal("", output.ToString());
    }
}
