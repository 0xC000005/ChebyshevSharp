using MathNet.Numerics.LinearAlgebra;

namespace ChebyshevSharp.Tests;

/// <summary>The basis matrix, checked against polynomials by hand and models with a known solution.</summary>
public class BasisTests
{
    private static readonly double[][] Box = [[0, 2], [-1, 1]];
    private static readonly double[][] Points = [[0.3, -0.7], [1, 0], [2, 1], [0, 0.25]];  // y = 0 is a node.

    private static ChebyshevApproximation Grid(double[][] domain, int[] nNodes) =>
        new((Func<double[], double>?)null, domain, nNodes, deferBuild: true);

    private static Matrix<double> Matrix(ChebyshevApproximation model, double[][] points, int[]? order = null) =>
        Matrix<double>.Build.DenseOfArray(model.Basis(points, order));

    private static Vector<double> Vector(IEnumerable<double> values) =>
        Vector<double>.Build.DenseOfEnumerable(values);

    private static Matrix<double> Identity(int n) => Matrix<double>.Build.DenseIdentity(n);

    /// <summary>Points and weights for the mean over a standard normal variable, by the trapezoid rule.</summary>
    private static (double Shock, double Weight)[] NormalRule()
    {
        double[] shocks = Enumerable.Range(-14, 29).Select(k => k / 2.0).ToArray();
        double total = shocks.Sum(z => Math.Exp(-z * z / 2));
        return Array.ConvertAll(shocks, z => (z, Math.Exp(-z * z / 2) / total));
    }

    public static TheoryData<int[]?, Func<double, double, double>> Derivatives => new()
    {
        { null, (x, y) => x * x * x * y + 2 * y * y * y * y },
        { [1, 0], (x, y) => 3 * x * x * y },
        { [0, 2], (x, y) => 24 * y * y },
        { [2, 1], (x, y) => 6 * x },
    };

    [Theory]
    [MemberData(nameof(Derivatives))]
    public void ValuesAndDerivativesOfAPolynomial(int[]? order, Func<double, double, double> expected)
    {
        var model = Grid(Box, [4, 5]);
        var values = Vector(model.GetEvaluationPoints().Chunk(2).Select(p => p[0] * p[0] * p[0] * p[1] + 2 * Math.Pow(p[1], 4)));
        var got = Matrix(model, Points, order) * values;
        for (int i = 0; i < Points.Length; i++)
            Assert.Equal(expected(Points[i][0], Points[i][1]), got[i], tolerance: 1e-12);
    }

    [Fact]
    public void ANodeSelectsItsOwnValue()
    {
        var model = Grid([[0, 2], [-1, 1], [3, 4]], [2, 3, 4]);
        double[,] basis = model.Basis(model.GetEvaluationPoints().Chunk(3).ToArray());
        Assert.Equal(Matrix<double>.Build.DenseIdentity(24).ToArray(), basis);
    }

    [Fact]
    public void TwoNodesGiveTheLineThroughThem()
    {
        double a = Math.Sqrt(2) / 4;  // The nodes are 0.5 - a and 0.5 + a.
        double[,] basis = Grid([[0, 1]], [2]).Basis([[0], [0.5]]);
        Assert.Equal((a + 0.5) / (2 * a), basis[0, 0], 14);
        Assert.Equal((a - 0.5) / (2 * a), basis[0, 1], 14);
        Assert.Equal(0.5, basis[1, 0], 14);
        Assert.Equal(0.5, basis[1, 1], 14);
    }

    [Fact]
    public void TheMatrixIsTheSameBeforeAndAfterBuild()
    {
        var model = new ChebyshevApproximation(p => p[0] * p[1], Box, [4, 5]);
        double[,] before = model.Basis(Points);
        Assert.False(model.Built);
        Assert.Throws<InvalidOperationException>(() => model.Eval(Points[0]));
        model.Build();
        Assert.Equal(before, model.Basis(Points));
        Assert.Equal(0.3 * -0.7, model.Eval(Points[0]), 14);
    }

    [Fact]
    public void WrongCallsAreErrors()
    {
        var model = Grid(Box, [4, 5]);
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Basis([[0.5, 1.5]]));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.Basis(Points, [3, 0]));
        Assert.Throws<ArgumentException>(() => model.Basis([[0.5]]));
        Assert.Contains("made without one", Assert.Throws<InvalidOperationException>(model.Build).Message);

        var automatic = new ChebyshevApproximation(p => p[0], [[0, 1]], errorThreshold: 1e-6);
        Assert.Throws<InvalidOperationException>(() => automatic.Basis([[0.5]]));

        Assert.Equal(0, model.Basis([]).GetLength(0));
        // 40,000 points and 62,500 nodes: too many for one array.
        double[][] many = Enumerable.Repeat(new[] { 0.5, 0.5 }, 40_000).ToArray();
        Assert.Throws<OverflowException>(() => Grid(Box, [250, 250]).Basis(many));
    }

    [Fact]
    public void AFunctionalEquationHasTheSolutionFoundByHand()
    {
        // v(x) = x + v(x / 2) / 2 has the solution 4x / 3.
        var model = Grid([[0, 1]], [3]);
        double[] x = model.GetEvaluationPoints();
        var half = Matrix(model, Array.ConvertAll(x, xi => new[] { xi / 2 }));
        model.SetOriginalFunctionValues((Identity(3) - 0.5 * half).Solve(Vector(x)).ToArray());
        Assert.Equal(0.8, model.Eval([0.6]), 14);
    }

    /// <summary>Price-dividend ratio when dividend growth is an AR(1). Burnside (1998) sums it exactly.</summary>
    [Fact]
    public void PricingEquationHasBurnsidesSolution()
    {
        const double beta = 0.95, theta = -1.5, mean = 0.0179, rho = -0.139, sigma = 0.0348;
        var model = Grid([[mean - 0.3, mean + 0.3]], [12]);
        double[] x = model.GetEvaluationPoints();
        var p = Matrix<double>.Build.Dense(12, 12);
        foreach (var (shock, weight) in NormalRule())
        {
            double[] growth = Array.ConvertAll(x, g => mean + rho * (g - mean) + sigma * shock);
            var discount = Vector(growth.Select(g => weight * beta * Math.Exp(theta * g)));
            p += Matrix<double>.Build.DiagonalOfDiagonalVector(discount) * Matrix(model, growth.Chunk(1).ToArray());
        }
        model.SetOriginalFunctionValues((Identity(12) - p).Solve(p.RowSums()).ToArray());

        foreach (double deviation in new[] { -0.25, 0, 0.1 })
        {
            double exact = 0;
            for (int i = 1; i < 2000; i++)
            {
                double power = Math.Pow(rho, i), scale = theta * sigma / (1 - rho);
                double a = theta * mean * i + scale * scale / 2 * (
                    i - 2 * rho * (1 - power) / (1 - rho) + rho * rho * (1 - power * power) / (1 - rho * rho));
                double b = theta * rho * (1 - power) / (1 - rho);
                exact += Math.Pow(beta, i) * Math.Exp(a + b * deviation);
            }
            Assert.Equal(1, model.Eval([mean + deviation]) / exact, tolerance: 1e-8);
        }
    }

    /// <summary>Growth with log utility and full depreciation: save alpha * beta of output.</summary>
    [Fact]
    public void PolicyIterationFindsTheBrockMirmanPolicy()
    {
        const double alpha = 0.36, beta = 0.95, rho = 0.9, sigma = 0.008;
        var model = Grid([[0.05, 0.6], [-0.6, 0.6]], [20, 5]);
        double[][] states = model.GetEvaluationPoints().Chunk(2).ToArray();
        var output = Vector(states.Select(s => Math.Exp(s[1]) * Math.Pow(s[0], alpha)));
        var saved = 0.3 * output;

        Matrix<double> Expected(int order)
        {
            var sum = Matrix<double>.Build.Dense(100, 100);
            foreach (var (shock, weight) in NormalRule())
                sum += beta * weight * Matrix(model, states.Select((s, i) => new[] { saved[i], rho * s[1] + sigma * shock }).ToArray(), [order, 0]);
            return sum;
        }

        for (int pass = 0; pass < 4; pass++)
        {
            var spent = output - saved;
            var value = (Identity(100) - Expected(0)).Solve(spent.PointwiseLog());
            var slope = Expected(1) * value;
            var curvature = Expected(2) * value;
            saved += (slope - 1 / spent).PointwiseDivide(1 / spent.PointwisePower(2) - curvature);
        }
        for (int i = 0; i < 100; i++)
            Assert.Equal(alpha * beta, saved[i] / output[i], tolerance: 1e-4 * alpha * beta);
    }
}
