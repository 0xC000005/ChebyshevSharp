namespace ChebyshevSharp.Tests;

/// <summary>After a reorder every call still uses the caller's dimensions.</summary>
public class TtCallerOrderTests
{
    private static readonly double[][] Domain = [[-1, 1], [0, 2], [1, 4], [-3, 0]];
    private static readonly int[] Counts = [3, 4, 5, 6];
    private static readonly double[] Point = [0.3, 1.1, 2.5, -0.7];

    private static double F(double[] x) => x[0] * x[1] + x[1] * x[1] * x[2] - x[3] * x[2] + x[0] * x[0];

    private static ChebyshevTT Built()
    {
        var tt = new ChebyshevTT(F, Domain, Counts);
        tt.Build(method: "svd");
        return tt;
    }

    private static readonly ChebyshevTT Given = Built();
    private static readonly ChebyshevTT Reordered = Given.Reorder([2, 0, 3, 1]);

    [Fact]
    public void CountsAndDomainKeepTheCallersOrder()
    {
        Assert.Equal([2, 0, 3, 1], Reordered.DimOrder);
        Assert.Equal(Counts, Reordered.NNodes);
        Assert.Equal(Domain, Reordered.Domain);
        string[] given = Given.ToString().Split('\n'), reordered = Reordered.ToString().Split('\n');
        Assert.Equal(given[1], reordered[1]);
        Assert.Equal(given.Single(s => s.Contains("Domain:")), reordered.Single(s => s.Contains("Domain:")));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SeveralDimensionsAreFixedInOneCall(bool reordered)
    {
        var sliced = (reordered ? Reordered : Given).Slice((0, Point[0]), (2, Point[2]));
        Assert.Equal([4, 6], sliced.NNodes);
        Assert.Equal([Domain[1], Domain[3]], sliced.Domain);
        Assert.Equal(F(Point), sliced.Eval([Point[1], Point[3]]), 1e-12);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SeveralDimensionsAreAddedInOneCall(bool reordered)
    {
        var extruded = (reordered ? Reordered : Given).Extrude((3, [5, 6], 7), (0, [7, 8], 2));
        Assert.Equal([2, 3, 4, 7, 5, 6], extruded.NNodes);
        Assert.Equal([[7, 8], Domain[0], Domain[1], [5, 6], Domain[2], Domain[3]], extruded.Domain);
        Assert.Equal(F(Point), extruded.Eval([7.2, Point[0], Point[1], 5.9, Point[2], Point[3]]), 1e-12);
    }

    [Fact]
    public void OneDimensionCannotBeNamedTwice()
    {
        Assert.Throws<ArgumentException>(() => Given.Slice((0, 0.1), (0, 0.2)));
        Assert.Throws<ArgumentException>(() => Given.Extrude((0, [0, 1], 3), (0, [0, 1], 3)));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EveryEvaluationGivesTheSameDerivatives(bool reordered)
    {
        var tt = reordered ? Reordered : Given;
        double[][] points = [Point, [-1, 0, 1, -3], [1, 2, 4, 0]];
        (int[] Order, double AtPoint)[] cases =
        [
            ([0, 0, 0, 0], F(Point)),
            ([1, 0, 0, 0], Point[1] + 2 * Point[0]),
            ([0, 2, 1, 0], 2),
            ([0, 0, 1, 1], -1),
        ];
        foreach (var (order, atPoint) in cases)
        {
            double[] single = Array.ConvertAll(points, p => tt.Eval(p, order));
            Assert.Equal(atPoint, single[0], 1e-11);
            Assert.Equal(single, tt.EvalBatch(points, order));
            Assert.Equal(single, Array.ConvertAll(points, p => tt.EvalMulti(p, [order])[0]));
            int id = tt.GetDerivativeId(order);
            Assert.Equal(single, Array.ConvertAll(points, p => tt.Eval(p, id)));
        }
        Assert.Equal(Array.ConvertAll(points, p => tt.Eval(p)), tt.EvalBatch(points));
        Assert.Throws<ArgumentOutOfRangeException>(() => tt.Eval(Point, [3, 0, 0, 0]));
        Assert.Throws<ArgumentOutOfRangeException>(() => tt.EvalBatch(points, [3, 0, 0, 0]));
    }

    [Fact]
    public void CombiningDifferentStorageOrdersAsksForAReorder()
    {
        foreach (Action combine in new Action[]
                 {
                     () => _ = Given + Reordered,
                     () => _ = Given - Reordered,
                     () => Given.InnerProduct(Reordered),
                 })
            Assert.Contains("Reorder(", Assert.Throws<ArgumentException>(combine).Message);
        Assert.Equal(2 * F(Point), (Given + Reordered.Reorder(Given.DimOrder)).Eval(Point), 1e-11);
    }
}
