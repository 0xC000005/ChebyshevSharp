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
    [Fact]
    public void OnlyCopiesAndReorderedModelsKeepTheDescriptor()
    {
        static double F(double[] x) => x[0] * x[1];
        double[][] domain = [[-1, 1], [-1, 1]];
        var dense = new ChebyshevApproximation(F, domain, [3, 3]) { Descriptor = "source" };
        var spline = new ChebyshevSpline(F, domain, [3, 3], [[0], []]) { Descriptor = "source" };
        var slider = new ChebyshevSlider(F, domain, [3, 3], [[0], [1]], [0, 0]) { Descriptor = "source" };
        var train = new ChebyshevTT(F, domain, [3, 3]) { Descriptor = "source" };
        dense.Build();
        spline.Build();
        slider.Build();
        train.Build();

        Assert.All(
            new[] { dense.Clone().Descriptor, spline.Clone().Descriptor, slider.Clone().Descriptor,
                train.Clone().Descriptor, train.Reorder([1, 0]).Descriptor },
            descriptor => Assert.Equal("source", descriptor));
        (int, double[], int) axis = (2, [0, 1], 3);
        Assert.All(
            new[]
            {
                dense.Slice((0, 0.5)).Descriptor, dense.Extrude(axis).Descriptor, dense.IntegrateOut(0).Descriptor,
                (dense + dense).Descriptor, (dense * 2).Descriptor,
                spline.Slice((0, 0.5)).Descriptor, spline.Extrude(axis).Descriptor, spline.IntegrateOut(0).Descriptor,
                (spline + spline).Descriptor, (spline * 2).Descriptor,
                slider.Slice((0, 0.5)).Descriptor, slider.Extrude(axis).Descriptor, slider.IntegrateOut(0).Descriptor,
                (slider + slider).Descriptor, (slider * 2).Descriptor,
                train.Slice((0, 0.5)).Descriptor, train.Extrude(axis).Descriptor, train.IntegrateOut(0).Descriptor,
                (train + train).Descriptor, (train * 2).Descriptor,
            },
            Assert.Null);

        train.ScalarMulInPlace(2);
        Assert.Equal("source", train.Descriptor);
    }
}
