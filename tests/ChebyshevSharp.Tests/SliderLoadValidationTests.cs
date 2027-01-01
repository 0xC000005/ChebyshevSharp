using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using Xunit;

using State = ChebyshevSharp.ChebyshevSlider.SliderSerializationState;

namespace ChebyshevSharp.Tests;

public class SliderLoadValidationTests
{
    public static IEnumerable<object[]> MalformedStates
    {
        get
        {
            yield return Case("zero dimensions", s => s.NumDimensions = 0);
            yield return Case("null domain", s => s.Domain = null!);
            yield return Case("short domain", s => s.Domain = new[] { new[] { -1.0, 1.0 } });
            yield return Case("null domain row", s => s.Domain = new double[][] { new[] { -1.0, 1.0 }, null! });
            yield return Case("bad domain row length", s => s.Domain = new[] { new[] { -1.0 }, new[] { -2.0, 2.0 } });
            yield return Case("reversed domain", s => s.Domain![0] = new[] { 1.0, -1.0 });
            yield return Case("null node counts", s => s.NNodes = null!);
            yield return Case("short node counts", s => s.NNodes = new[] { 2 });
            yield return Case("non-positive node count", s => s.NNodes![1] = 0);
            yield return Case("negative max derivative order", s => s.MaxDerivativeOrder = -1);
            yield return Case("null pivot point", s => s.PivotPoint = null!);
            yield return Case("short pivot point", s => s.PivotPoint = new[] { 0.0 });
            yield return Case("null partition", s => s.Partition = null!);
            yield return Case("null partition group", s => s.Partition = new int[][] { new[] { 0 }, null! });
            yield return Case("null slides", s => s.Slides = null!);
            yield return Case("short slides", s => s.Slides = new[] { s.Slides[0] });
            yield return Case("null slide", s => s.Slides[0] = null!);
            yield return Case("duplicate partition dimension", s => s.Partition = new[] { new[] { 0 }, new[] { 0 } });
            yield return Case("out-of-range partition dimension", s => s.Partition = new[] { new[] { 0 }, new[] { 2 } });
            yield return Case("null derivative order row", s => s.RegisteredDerivativeOrders = new int[][] { null! });
            yield return Case("short derivative order row", s => s.RegisteredDerivativeOrders = new[] { new[] { 0 } });
            yield return Case("negative derivative order", s => s.RegisteredDerivativeOrders = new[] { new[] { 0, -1 } });
            yield return Case("derivative order above max", s =>
            {
                s.MaxDerivativeOrder = 1;
                s.RegisteredDerivativeOrders = new[] { new[] { 2, 0 } };
            });
            yield return Case("slide node count parent mismatch", s => s.NNodes![0] = 3);
            yield return Case("wrong slide tensor length", s => s.Slides[0].TensorValues = new[] { 1.0 });
            yield return Case("null slide tensor values", s => s.Slides[0].TensorValues = null!);
        }
    }

    [Theory]
    [MemberData(nameof(MalformedStates))]
    public void Load_WithMalformedState_ThrowsInvalidData(string name, string json)
    {
        Assert.NotEmpty(name);
        string path = WriteTempJson(json);
        try
        {
            InvalidDataException ex = Assert.Throws<InvalidDataException>(() => ChebyshevSlider.Load(path));
            Assert.NotEmpty(ex.Message);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static object[] Case(string name, Action<State> mutate)
    {
        State state = ValidState();
        mutate(state);
        return new object[] { name, JsonSerializer.Serialize(state) };
    }

    private static State ValidState() => new()
    {
        NumDimensions = 2,
        Domain = [[-1.0, 1.0], [-2.0, 2.0]],
        NNodes = [2, 2],
        Partition = [[0], [1]],
        PivotPoint = [0.0, 0.0],
        Slides = [new() { TensorValues = [-1.0, 1.0] }, new() { TensorValues = [-2.0, 2.0] }],
    };

    private static string WriteTempJson(string json)
    {
        string path = Path.GetTempFileName();
        File.WriteAllText(path, json);
        return path;
    }
}
