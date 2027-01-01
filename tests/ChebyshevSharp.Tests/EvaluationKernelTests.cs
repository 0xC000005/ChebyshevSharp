using ChebyshevSharp.Internal;

namespace ChebyshevSharp.Tests;

public class EvaluationKernelTests
{
    [Theory]
    [InlineData(new[] { 7 })]
    [InlineData(new[] { 3, 4 })]
    [InlineData(new[] { 2, 3, 4, 5 })]
    [InlineData(new[] { 1, 5, 1 })]
    [InlineData(new[] { 3, 5000 })]
    [InlineData(new[] { 2, 3, 2049 })]
    public void ContractMatchesDirectSum(int[] shape)
    {
        var rng = new Random(7);
        double[] tensor = Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b))
            .Select(_ => rng.NextDouble() - 0.5).ToArray();
        // Zero weights are skipped, so include some.
        double[][] weights = shape.Select(n => Enumerable.Range(0, n)
            .Select(i => n > 1 && i % 3 == 1 ? 0.0 : rng.NextDouble() - 0.5).ToArray()).ToArray();

        double expected = 0;
        for (int flat = 0; flat < tensor.Length; flat++)
        {
            double term = tensor[flat];
            for (int d = shape.Length - 1, rest = flat; d >= 0; rest /= shape[d--])
                term *= weights[d][rest % shape[d]];
            expected += term;
        }

        Assert.Equal(expected, BarycentricKernel.Contract(tensor, weights), 1e-13);
        // Pooled buffers still hold the first result here.
        Assert.Equal(expected, BarycentricKernel.Contract(tensor, weights), 1e-13);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void EvaluationWeightsDifferentiatePolynomialsExactly(int order)
    {
        double[] nodes = BarycentricKernel.MakeNodesForDim(-1, 2, 6);
        double[] weights = BarycentricKernel.RootWeights(nodes);
        double[,] matrix = BarycentricKernel.ComputeDifferentiationMatrix(nodes, weights);

        // Between nodes and exactly on a node.
        foreach (double x in new[] { 0.3, nodes[2] })
        {
            double[] w = BarycentricKernel.EvaluationWeights(x, nodes, weights, matrix, order);
            double actual = nodes.Zip(w, (node, weight) => node * node * node * weight).Sum();
            double expected = order switch { 0 => x * x * x, 1 => 3 * x * x, 2 => 6 * x, _ => 6 };
            Assert.Equal(expected, actual, 1e-11);
        }
    }

    [Fact]
    public void AllEvaluationMethodsAgree()
    {
        var model = new ChebyshevApproximation(
            (x, _) => Math.Exp(0.3 * x[0]) * Math.Sin(x[1] + x[2]), 3,
            [[-1, 1], [0, 2], [-2, 1]], [9, 11, 12]);
        model.Build(verbose: false);
        double node = model.NodeArrays[1][4];
        double[][] points = [[0.2, 0.7, -0.4], [-1, node, 1]];
        int[][] orders = [[0, 0, 0], [1, 0, 0], [0, 2, 0], [1, 0, 1]];

        foreach (int[] order in orders)
        {
            double[] batch = model.VectorizedEvalBatch(points, order);
            for (int i = 0; i < points.Length; i++)
            {
                double value = model.VectorizedEval(points[i], order);
                Assert.Equal(value, model.Eval(points[i], order));
                Assert.Equal(value, batch[i]);
                Assert.Equal(value, model.VectorizedEvalMulti(points[i], [order])[0]);
            }
        }
    }

    [Fact]
    public void OneDimensionalMethodsAgree()
    {
        var model = new ChebyshevApproximation((x, _) => Math.Exp(x[0]), 1, [[-1, 1]], [16]);
        model.Build(verbose: false);
        double[][] points = [[0.3], [model.NodeArrays[0][5]]];

        for (int order = 0; order <= 2; order++)
        {
            double[] batch = model.VectorizedEvalBatch(points, [order]);
            for (int i = 0; i < points.Length; i++)
            {
                Assert.Equal(Math.Exp(points[i][0]), batch[i], 1e-10);
                Assert.Equal(batch[i], model.VectorizedEval(points[i], [order]));
                Assert.Equal(batch[i], model.VectorizedEvalMulti(points[i], [[order]])[0], 1e-10);
            }
        }
    }

    [Theory]
    [InlineData(1, 0)]
    [InlineData(0, 1)]
    [InlineData(2, 1)]
    public void LargeDerivativeBatchesMatchSinglePoints(int order0, int order1)
    {
        var model = new ChebyshevApproximation(
            (x, _) => Math.Exp(0.3 * x[0]) * Math.Sin(x[1]), 2, [[-1, 1], [0, 2]], [8, 9]);
        model.Build(verbose: false);
        // Enough points that the grid is differentiated once instead of the weights.
        double[][] points = Enumerable.Range(0, 40)
            .Select(i => new[] { Math.Sin(i), 1 + Math.Cos(i) }).ToArray();

        double[] batch = model.VectorizedEvalBatch(points, [order0, order1]);

        for (int i = 0; i < points.Length; i++)
            Assert.Equal(model.VectorizedEval(points[i], [order0, order1]), batch[i], 1e-11);
    }
}
