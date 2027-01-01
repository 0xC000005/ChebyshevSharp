namespace ChebyshevSharp.Tests;

public class DescriptorTests
{
    [Fact]
    public void SummaryShowsADescriptorWhenThereIsOne()
    {
        static double F(double[] x) => x[0];
        double[][] domain = [[-1, 1]];
        var dense = new ChebyshevApproximation(F, domain, [3]);
        var spline = new ChebyshevSpline(F, domain, [3], [[0]]);
        var slider = new ChebyshevSlider(F, domain, [3], [[0]], [0]);
        var train = new ChebyshevTT(F, domain, [3]);
        (object Model, Action<string?> Describe)[] models =
        [
            (dense, text => dense.Descriptor = text),
            (spline, text => spline.Descriptor = text),
            (slider, text => slider.Descriptor = text),
            (train, text => train.Descriptor = text),
        ];

        foreach (var (model, describe) in models)
        {
            string plain = model.ToString()!;
            Assert.DoesNotContain("Descriptor", plain);
            describe("USD swaption");
            string[] lines = model.ToString()!.Split('\n');
            Assert.Equal(plain.Split('\n').Length + 1, lines.Length);
            Assert.EndsWith("USD swaption", lines[^1]);
            describe("");
            Assert.Equal(plain, model.ToString());
        }
    }
}
