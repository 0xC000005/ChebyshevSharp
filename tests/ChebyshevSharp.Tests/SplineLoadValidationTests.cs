using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using Xunit;

using State = ChebyshevSharp.ChebyshevSpline.SplineSerializationState;

namespace ChebyshevSharp.Tests;

public class SplineLoadValidationTests
{
    public static IEnumerable<object[]> MalformedStates
    {
        get
        {
            yield return Case("zero dimensions", s => s.NumDimensions = 0);
            yield return Case("null domain", s => s.Domain = null!);
            yield return Case("short domain", s => s.Domain = System.Array.Empty<double[]>());
            yield return Case("null domain row", s => s.Domain = new double[][] { null! });
            yield return Case("bad domain row length", s => s.Domain = new[] { new[] { -1.0 } });
            yield return Case("reversed domain", s => s.Domain![0] = new[] { 1.0, -1.0 });
            yield return Case("null node counts", s => s.NNodes = null!);
            yield return Case("short node counts", s => s.NNodes = System.Array.Empty<int>());
            yield return Case("non-positive node count", s => s.NNodes![0] = 0);
            yield return Case("null knots", s => s.Knots = null!);
            yield return Case("short knots", s => s.Knots = System.Array.Empty<double[]>());
            yield return Case("null knot row", s => s.Knots = new double[][] { null! });
            yield return Case("knot outside domain", s => s.Knots = new[] { new[] { 2.0 } });
            yield return Case("unsorted knots", MakeUnsortedKnots);
            yield return Case("null piece states", s => s.PieceStates = null!);
            yield return Case("short piece states", s => s.PieceStates = []);
            yield return Case("null piece state", s => s.PieceStates[0] = null!);
            yield return Case("negative max derivative order", s => s.MaxDerivativeOrder = -1);
            yield return Case("negative error threshold", s => s.ErrorThreshold = -1.0);
            yield return Case("non-positive max n", s => s.MaxN = 0);
            yield return Case("wrong original node count length", s => s.OriginalNNodes = new int?[] { 2, 2 });
            yield return Case("non-positive original node count", s => s.OriginalNNodes = new int?[] { 0 });
            yield return Case("wrong nested node count length", s => s.NestedNNodes = new[] { new[] { 2 }, new[] { 2 } });
            yield return Case("null nested node row", s => s.NestedNNodes = new int[][] { null! });
            yield return Case("short nested node row", s => s.NestedNNodes = new[] { System.Array.Empty<int>() });
            yield return Case("non-positive nested node count", s => s.NestedNNodes = new[] { new[] { 0 } });
            yield return Case("null derivative order row", s => s.RegisteredDerivativeOrders = new int[][] { null! });
            yield return Case("short derivative order row", s => s.RegisteredDerivativeOrders = new[] { System.Array.Empty<int>() });
            yield return Case("negative derivative order", s => s.RegisteredDerivativeOrders = new[] { new[] { -1 } });
            yield return Case("derivative order above max", s =>
            {
                s.MaxDerivativeOrder = 1;
                s.RegisteredDerivativeOrders = new[] { new[] { 2 } };
            });
            yield return Case("extra piece", s => s.PieceStates = [s.PieceStates[0], s.PieceStates[0]]);
            yield return Case("null piece node counts", s => s.PieceStates[0].NNodes = null!);
            yield return Case("wrong piece tensor length", s => s.PieceStates[0].TensorValues = new[] { 1.0 });
            yield return Case("null piece tensor values", s => s.PieceStates[0].TensorValues = null!);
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
            InvalidDataException ex = Assert.Throws<InvalidDataException>(() => ChebyshevSpline.Load(path));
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
        NumDimensions = 1,
        Domain = [[-1.0, 1.0]],
        NNodes = [2],
        Knots = [[]],
        PieceStates = [new() { NNodes = [2], TensorValues = [-1.0, 1.0] }],
    };

    private static void MakeUnsortedKnots(State state)
    {
        state.Knots = [[0.5, -0.5]];
        state.PieceStates = [state.PieceStates[0], state.PieceStates[0], state.PieceStates[0]];
    }

    private static string WriteTempJson(string json)
    {
        string path = Path.GetTempFileName();
        File.WriteAllText(path, json);
        return path;
    }
}
