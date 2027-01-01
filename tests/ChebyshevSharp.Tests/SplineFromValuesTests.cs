using ChebyshevSharp.Tests.Helpers;

namespace ChebyshevSharp.Tests;

public class SplineFromValuesTests
{
    [Fact]
    public void Eval_MatchesBuild_1D()
    {
        double F(double[] x) => Math.Abs(x[0]);
        var (a, b) = TestFixtures.BuildBothWaysSpline(
            F, 1, new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });

        double[] pts = { -0.7, -0.3, 0.1, 0.5, 0.9 };
        foreach (double p in pts)
        {
            double va = a.Eval(new[] { p }, new[] { 0 });
            double vb = b.Eval(new[] { p }, new[] { 0 });
            Assert.Equal(va, vb);
        }
    }

    [Fact]
    public void Eval_MatchesBuild_2D()
    {
        double F(double[] x) => Math.Max(x[0] - 100.0, 0.0) * Math.Exp(-0.05 * x[1]);
        var (a, b) = TestFixtures.BuildBothWaysSpline(
            F, 2,
            new[] { new[] { 80.0, 120.0 }, new[] { 0.25, 1.0 } },
            new[] { 15, 15 },
            new[] { new[] { 100.0 }, Array.Empty<double>() });

        double va = a.Eval(new[] { 110.0, 0.5 }, new[] { 0, 0 });
        double vb = b.Eval(new[] { 110.0, 0.5 }, new[] { 0, 0 });
        Assert.Equal(va, vb);
    }

    [Fact]
    public void Derivatives_Match()
    {
        double F(double[] x) => Math.Abs(x[0]);
        var (a, b) = TestFixtures.BuildBothWaysSpline(
            F, 1, new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });

        // First derivative on each piece
        double da = a.Eval(new[] { 0.5 }, new[] { 1 });
        double db = b.Eval(new[] { 0.5 }, new[] { 1 });
        Assert.Equal(da, db);

        da = a.Eval(new[] { -0.5 }, new[] { 1 });
        db = b.Eval(new[] { -0.5 }, new[] { 1 });
        Assert.Equal(da, db);
    }

    [Fact]
    public void Integrate_Full()
    {
        double F(double[] x) => Math.Abs(x[0]);
        var (a, b) = TestFixtures.BuildBothWaysSpline(
            F, 1, new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });

        double ia = a.Integrate();
        double ib = b.Integrate();
        Assert.Equal(ia, ib);
    }

    [Fact]
    public void Roots_Match()
    {
        double F(double[] x) => x[0] * x[0] - 0.25;
        var (a, b) = TestFixtures.BuildBothWaysSpline(
            F, 1, new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });

        double[] rootsA = a.Roots();
        double[] rootsB = b.Roots();

        Assert.Equal(rootsA.Length, rootsB.Length);
        for (int i = 0; i < rootsA.Length; i++)
            TestFixtures.AssertClose(rootsA[i], rootsB[i]);
    }

    [Fact]
    public void SaveLoad_RoundTrip()
    {
        double F(double[] x) => Math.Abs(x[0]);
        var (_, b) = TestFixtures.BuildBothWaysSpline(
            F, 1, new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });

        string path = Path.GetTempFileName();
        try
        {
            b.Save(path);
            var loaded = ChebyshevSpline.Load(path);
            Assert.Equal(
                b.Eval(new[] { 0.5 }, new[] { 0 }),
                loaded.Eval(new[] { 0.5 }, new[] { 0 }));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void NoKnots_MatchesApproximation()
    {
        double F(double[] x) => Math.Sin(x[0]);

        // Spline with no knots => 1 piece, should match ChebyshevApproximation
        var (spline, _) = TestFixtures.BuildBothWaysSpline(
            F, 1, new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { Array.Empty<double>() });

        var approx = new ChebyshevApproximation(F,
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 });
        approx.Build();

        double vs = spline.Eval(new[] { 0.5 }, new[] { 0 });
        double va = approx.Eval(new[] { 0.5 }, new[] { 0 });
        TestFixtures.AssertClose(vs, va);
    }

    [Fact]
    public void ErrorEstimate_Matches()
    {
        double F(double[] x) => Math.Abs(x[0]);
        var (a, b) = TestFixtures.BuildBothWaysSpline(
            F, 1, new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });

        Assert.Equal(a.ErrorEstimate(), b.ErrorEstimate());
    }

    [Fact]
    public void BatchEval_Matches()
    {
        double F(double[] x) => Math.Abs(x[0]);
        var (a, b) = TestFixtures.BuildBothWaysSpline(
            F, 1, new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });

        var points = new[] { new[] { -0.5 }, new[] { 0.3 }, new[] { 0.8 } };
        double[] ra = a.EvalBatch(points, new[] { 0 });
        double[] rb = b.EvalBatch(points, new[] { 0 });

        Assert.Equal(ra.Length, rb.Length);
        for (int i = 0; i < ra.Length; i++)
            Assert.Equal(ra[i], rb[i]);
    }

    [Fact]
    public void MultiEval_Matches()
    {
        double F(double[] x) => Math.Abs(x[0]);
        var (a, b) = TestFixtures.BuildBothWaysSpline(
            F, 1, new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });

        double[] ra = a.EvalMulti(new[] { 0.5 }, new[] { new[] { 0 }, new[] { 1 } });
        double[] rb = b.EvalMulti(new[] { 0.5 }, new[] { new[] { 0 }, new[] { 1 } });

        Assert.Equal(ra.Length, rb.Length);
        for (int i = 0; i < ra.Length; i++)
            Assert.Equal(ra[i], rb[i]);
    }

    [Fact]
    public void Build_OnFromValues_Raises()
    {
        double F(double[] x) => Math.Abs(x[0]);
        var (_, b) = TestFixtures.BuildBothWaysSpline(
            F, 1, new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });

        var ex = Assert.Throws<InvalidOperationException>(() => b.Build());
        Assert.Contains("no function", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void EndToEnd_Workflow()
    {
        // Full workflow: Nodes() -> external eval -> FromValues() -> evaluate
        var info = ChebyshevSpline.Nodes(
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });

        double[][] pieceValues = new double[info.NumPieces][];
        for (int p = 0; p < info.NumPieces; p++)
        {
            var piece = info.Pieces[p];
            pieceValues[p] = new double[piece.FullGrid.Length];
            for (int i = 0; i < piece.FullGrid.Length; i++)
                pieceValues[p][i] = Math.Abs(piece.FullGrid[i][0]);
        }

        var spline = ChebyshevSpline.FromValues(
            pieceValues, new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });

        TestFixtures.AssertClose(0.5, spline.Eval(new[] { 0.5 }, new[] { 0 }), rtol: 1e-10);
        TestFixtures.AssertClose(0.7, spline.Eval(new[] { -0.7 }, new[] { 0 }), rtol: 1e-10);
    }

    // --- Edge cases ---

    [Fact]
    public void PieceCountMismatch_Raises()
    {
        // Provide wrong number of pieces
        var ex = Assert.Throws<ArgumentException>(() =>
            ChebyshevSpline.FromValues(
                new[] { new double[15] },  // 1 piece, but 2 needed
                new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
                new[] { new[] { 0.0 } }));  // knot => 2 pieces
        Assert.Contains("piece", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void PieceShapeMismatch_Raises()
    {
        // Provide wrong shape for one piece
        var ex = Assert.Throws<ArgumentException>(() =>
            ChebyshevSpline.FromValues(
                new[] { new double[15], new double[10] },  // piece 1 should be 15
                new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
                new[] { new[] { 0.0 } }));
        Assert.Contains("piece", ex.Message, StringComparison.OrdinalIgnoreCase);
    }
}
