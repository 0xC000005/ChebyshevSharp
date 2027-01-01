using System;
using Xunit;
using ChebyshevSharp;
using ChebyshevSharp.Tests.Helpers;

namespace ChebyshevSharp.Tests;

public class TtBuildMethodTests
{
    [Fact]
    public void Test_invalid_method_raises()
    {
        var tt = new ChebyshevTT(p => p[0], 1, new[] { new[] { -1.0, 1.0 } }, new[] { 5 });
        var ex = Assert.Throws<ArgumentException>(() => tt.Build(verbose: false, method: "bogus"));
        Assert.Contains("'cross' or 'svd'", ex.Message);
    }

    [Fact]
    public void Test_value_coeff_round_trip()
    {
        var rng = new Random(2);
        foreach ((int rL, int n, int rR) in new[] { (1, 8, 3), (2, 11, 4), (3, 5, 1) })
        {
            var v = new ChebyshevSharp.Internal.TensorTrainKernel.TtCore(rL, n, rR);
            for (int i = 0; i < v.Size; i++) v.Data[i] = rng.NextDouble() * 2 - 1;
            var c = ChebyshevSharp.Internal.TensorTrainKernel.ValueToCoeffCores(new[] { v })[0];
            var vBack = ChebyshevSharp.Internal.TensorTrainKernel.CoeffCoreToValueCore(c);
            for (int idx = 0; idx < v.Size; idx++)
                Assert.True(Math.Abs(v.Data[idx] - vBack.Data[idx]) < 1e-10,
                    $"round-trip failed at index {idx}: {v.Data[idx]} vs {vBack.Data[idx]}");
        }
    }

    [Fact]
    public void SaveAndLoadKeepMethodAndValues()
    {
        var tt = new ChebyshevTT(p => Math.Sin(p[0]), 1,
            new[] { new[] { -1.0, 1.0 } }, new[] { 6 });
        tt.Build(verbose: false, method: "cross");
        string path = Path.GetTempFileName();
        try
        {
            tt.Save(path);
            string json = File.ReadAllText(path);
            Assert.Contains("\"Method\":\"cross\"", json.Replace(" ", ""));
            var loaded = ChebyshevTT.Load(path);
            TestFixtures.AssertClose(tt.Eval(new[] { 0.3 }), loaded.Eval(new[] { 0.3 }), atol: 1e-12);
            Assert.Equal("cross", loaded.Method);
        }
        finally { if (File.Exists(path)) File.Delete(path); }
    }
}
