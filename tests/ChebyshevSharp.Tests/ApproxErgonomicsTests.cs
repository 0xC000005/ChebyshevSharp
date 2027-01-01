// tests/ChebyshevSharp.Tests/ApproxErgonomicsTests.cs
using ChebyshevSharp.Tests.Helpers;
using Xunit;

namespace ChebyshevSharp.Tests;

public class ApproxErgonomicsTests
{
    private static ChebyshevApproximation BuildSimple()
    {
        var approx = new ChebyshevApproximation(
            (p, _) => p[0] + p[1],
            numDimensions: 2,
            domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            nNodes: new[] { 5, 5 });
        approx.Build(verbose: false);
        return approx;
    }

    [Fact]
    public void Descriptor_get_returns_null_when_unset()
    {
        var approx = BuildSimple();
        Assert.Null(approx.GetDescriptor());
    }

    [Fact]
    public void Descriptor_set_then_get_roundtrip()
    {
        var approx = BuildSimple();
        approx.SetDescriptor("my approximation");
        Assert.Equal("my approximation", approx.GetDescriptor());
    }

    [Fact]
    public void IsConstructionFinished_true_after_Build()
    {
        var approx = BuildSimple();
        Assert.True(approx.IsConstructionFinished());
    }

    [Fact]
    public void IsConstructionFinished_true_after_arithmetic_result()
    {
        var approx = BuildSimple();
        var result = approx + approx;
        Assert.True(result.IsConstructionFinished());
    }

    [Fact]
    public void IsConstructionFinished_true_after_Extrude_result()
    {
        var approx = BuildSimple();
        var result = approx.Extrude((2, new[] { -1.0, 1.0 }, 5));
        Assert.True(result.IsConstructionFinished());
    }

    [Fact]
    public void IsConstructionFinished_true_after_Slice_result()
    {
        var approx = BuildSimple();
        var result = approx.Slice((1, 0.25));
        Assert.True(result.IsConstructionFinished());
    }

    [Fact]
    public void IsConstructionFinished_true_after_partial_Integrate_result()
    {
        var approx = BuildSimple();
        var result = (ChebyshevApproximation)approx.Integrate(dims: new[] { 1 });
        Assert.True(result.IsConstructionFinished());
    }

    [Fact]
    public void GetConstructorType_returns_function_for_Build_path()
    {
        var approx = BuildSimple();
        Assert.Equal("function", approx.GetConstructorType());
    }

    [Fact]
    public void GetConstructorType_returns_from_values_for_FromValues_factory()
    {
        var values = new double[5 * 5];
        for (int i = 0; i < values.Length; i++) values[i] = i * 0.1;
        var approx = ChebyshevApproximation.FromValues(
            values,
            numDimensions: 2,
            domain: new[] { new[] { -1.0, 1.0 }, new[] { -1.0, 1.0 } },
            nNodes: new[] { 5, 5 });
        Assert.Equal("from_values", approx.GetConstructorType());
    }

    [Fact]
    public void Unbuilt_automatic_model_says_that_its_node_counts_are_not_chosen()
    {
        var approx = new ChebyshevApproximation(
            (p, _) => p[0] + p[1], 2, [[-1, 1], [0, 2]], errorThreshold: 1e-6);
        Assert.Contains("Nodes:       auto", approx.ToString());
        foreach (double[] values in new double[][] { [1.0], [1.0, 2.0] })
        {
            var ex = Assert.Throws<InvalidOperationException>(() => approx.SetOriginalFunctionValues(values));
            Assert.Contains("adaptive node counts", ex.Message);
        }
    }

    [Fact]
    public void GetUsedNs_returns_resolved_node_counts()
    {
        var approx = BuildSimple();
        Assert.Equal(new[] { 5, 5 }, approx.GetUsedNs());
    }

    [Fact]
    public void GetMaxDerivativeOrder_returns_ctor_value()
    {
        var approx = new ChebyshevApproximation(
            (p, _) => p[0],
            numDimensions: 1,
            domain: new[] { new[] { -1.0, 1.0 } },
            nNodes: new[] { 5 },
            maxDerivativeOrder: 3);
        approx.Build(verbose: false);
        Assert.Equal(3, approx.GetMaxDerivativeOrder());
    }

    [Fact]
    public void AdditionalData_threaded_through_Build()
    {
        int callCount = 0;
        string? receivedTag = null;
        var approx = new ChebyshevApproximation(
            (p, data) =>
            {
                callCount++;
                receivedTag = (string?)data;
                return p[0];
            },
            numDimensions: 1,
            domain: new[] { new[] { -1.0, 1.0 } },
            nNodes: new[] { 5 },
            additionalData: "context-tag");
        approx.Build(verbose: false);

        Assert.Equal(5, callCount);
        Assert.Equal("context-tag", receivedTag);
        Assert.Equal("context-tag", approx.GetAdditionalData());
    }

    [Fact]
    public void AdditionalData_default_is_null()
    {
        var approx = BuildSimple();
        Assert.Null(approx.GetAdditionalData());
    }

    [Fact]
    public void GetEvaluationPoints_layout_is_row_major()
    {
        var approx = BuildSimple();  // 2D, nNodes=[5,5]
        double[] pts = approx.GetEvaluationPoints();
        int num = approx.GetNumEvaluationPoints();

        Assert.Equal(25, num);
        Assert.Equal(50, pts.Length);  // 25 points × 2 dims

        var nodeArrays = approx.NodeArrays;
        Assert.Equal(nodeArrays[0][0], pts[0]);
        Assert.Equal(nodeArrays[1][0], pts[1]);

        Assert.Equal(nodeArrays[0][4], pts[48]);
        Assert.Equal(nodeArrays[1][4], pts[49]);
    }

    [Fact]
    public void GetEvaluationPoints_returns_snapshot_on_each_call()
    {
        var approx = BuildSimple();
        double[] first = approx.GetEvaluationPoints();
        first[0] = 123.0;

        double[] second = approx.GetEvaluationPoints();
        Assert.NotSame(first, second);
        Assert.NotEqual(123.0, second[0]);
    }

    [Fact]
    public void GetErrorThreshold_returns_ctor_value_when_set()
    {
        var approx = new ChebyshevApproximation(
            (p, _) => Math.Sin(p[0]),
            numDimensions: 1,
            domain: new[] { new[] { -1.0, 1.0 } },
            nNodes: new int?[] { null },
            errorThreshold: 1e-6);
        approx.Build(verbose: false);
        Assert.Equal(1e-6, approx.GetErrorThreshold());
    }

    [Fact]
    public void GetErrorThreshold_returns_null_when_not_set()
    {
        var approx = BuildSimple();
        Assert.Null(approx.GetErrorThreshold());
    }

    [Fact]
    public void GetDerivativeId_returns_stable_int_per_orders_tuple()
    {
        var approx = BuildSimple();
        int id1 = approx.GetDerivativeId(new[] { 1, 0 });
        int id2 = approx.GetDerivativeId(new[] { 0, 1 });
        int id1Again = approx.GetDerivativeId(new[] { 1, 0 });

        Assert.Equal(0, id1);
        Assert.Equal(1, id2);
        Assert.Equal(0, id1Again);
    }

    [Fact]
    public void EvalByDerivativeId_matches_EvalByOrders()
    {
        var approx = BuildSimple();
        int id = approx.GetDerivativeId(new[] { 1, 0 });
        double byOrders = approx.Eval(new[] { 0.3, 0.5 }, new[] { 1, 0 });
        double byId = approx.Eval(new[] { 0.3, 0.5 }, id);
        Assert.Equal(byOrders, byId, precision: 12);
    }

    [Fact]
    public void EvalByUnknownDerivativeId_throws()
    {
        var approx = BuildSimple();
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            approx.Eval(new[] { 0.3, 0.5 }, derivativeId: 99));
    }
}
