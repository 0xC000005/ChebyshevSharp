namespace ChebyshevSharp.Tests;

/// <summary>Results that used to be wrong without any error.</summary>
public class WrongAnswerTests
{
    private static double[][] Cube(int d) =>
        Enumerable.Range(0, d).Select(_ => new[] { -1.0, 1.0 }).ToArray();

    private static double Coupled(double[] x) =>
        Math.Exp(-(x[0] * x[1] + x[1] * x[2] + x[2] * x[3] + x[0] * x[3]));

    [Theory]
    [InlineData(3, 2, 1, 0)]
    [InlineData(2, 0, 3, 1)]
    [InlineData(0, 2, 1, 3)]
    public void Reorder_keeps_the_accuracy_of_the_fit(params int[] order)
    {
        var tt = new ChebyshevTT(Coupled, 4, Cube(4), [9, 9, 9, 9], maxRank: 12);
        tt.Build(verbose: false, method: "svd");
        var reordered = tt.Reorder(order);

        var rng = new Random(0);
        double before = 0, after = 0;
        for (int i = 0; i < 200; i++)
        {
            double[] x = Enumerable.Range(0, 4).Select(_ => 2 * rng.NextDouble() - 1).ToArray();
            before = Math.Max(before, Math.Abs(tt.Eval(x) - Coupled(x)));
            after = Math.Max(after, Math.Abs(reordered.Eval(x) - Coupled(x)));
        }
        Assert.InRange(after, 0, 3 * before);
    }

    [Theory]
    [InlineData(false, 1.0, 1.0)]
    [InlineData(true, 0.5, 0.25)]
    public void Automatic_spline_integrates_over_one_axis(bool partial, double below, double above)
    {
        static double F(double[] x, object? _) =>
            x[1] < 0 ? Math.Exp(x[0]) : Math.Exp(x[0]) * Math.Sin(12 * x[0]);
        var spline = new ChebyshevSpline(F, 2, Cube(2), knots: [[], [0.0]], errorThreshold: 1e-8);
        spline.Build(verbose: false);
        Assert.Equal(2, spline.Pieces.Select(p => p!.NNodes[0]).Distinct().Count());

        var result = (ChebyshevSpline)spline.Integrate([1], partial ? [(-0.5, 0.25)] : null);
        foreach (double x in new[] { -0.9, 0.1, 0.7 })
            Assert.Equal(Math.Exp(x) * (below + above * Math.Sin(12 * x)), result.Eval([x], [0]), 1e-7);
    }

    [Fact]
    public void Automatic_spline_integrates_when_two_axes_remain()
    {
        static double F(double[] x, object? _) =>
            x[2] < 0 ? x[0] + x[1] : Math.Sin(6 * x[0]) * Math.Cos(9 * x[1]);
        var spline = new ChebyshevSpline(F, 3, Cube(3), knots: [[], [], [0.0]], errorThreshold: 1e-7);
        spline.Build(verbose: false);
        var result = (ChebyshevSpline)spline.Integrate([2]);
        Assert.Equal(0.3 - 0.4 + Math.Sin(1.8) * Math.Cos(-3.6), result.Eval([0.3, -0.4], [0, 0]), 1e-6);
    }

    [Fact]
    public void TT_estimate_follows_the_scale_of_the_function()
    {
        static double Estimate(double scale)
        {
            var tt = new ChebyshevTT(x => scale * Math.Sin(x[0] + x[1] * x[2]), 3, Cube(3), [8, 8, 8]);
            tt.Build(verbose: false, method: "svd");
            return tt.ErrorEstimate() / scale;
        }

        double unit = Estimate(1);
        Assert.InRange(unit, 1e-8, 1e-3); // The true error is about 1e-6.
        Assert.Equal(1, Estimate(1e6) / unit, 1e-3);
        Assert.Equal(1, Estimate(1e-6) / unit, 1e-3);
    }

    [Fact]
    public void Estimate_sees_the_error_of_an_even_function()
    {
        static double Runge(double x) => 1 / (1 + 25 * x * x);
        var dense = new ChebyshevApproximation((x, _) => Runge(x[0]), 1, Cube(1), [20]);
        dense.Build(verbose: false);
        var tt = new ChebyshevTT(x => Runge(x[0]), 1, Cube(1), [20]);
        tt.Build(verbose: false, method: "svd");

        // The true error is 0.038.
        Assert.InRange(dense.ErrorEstimate(), 1e-3, 1);
        Assert.InRange(tt.ErrorEstimate(), 1e-3, 1);
    }

    [Theory]
    [InlineData(1, 5.0)]
    [InlineData(2, 0.0)]
    [InlineData(6, 0.0)]
    public void Estimate_ignores_the_constant_term(int n, double expected)
    {
        var dense = new ChebyshevApproximation((_, _) => 5.0, 1, Cube(1), [n]);
        dense.Build(verbose: false);
        Assert.Equal(expected, dense.ErrorEstimate(), 1e-14);
    }

    [Fact]
    public void Builds_repeat_without_a_seed()
    {
        static ChebyshevTT Build()
        {
            var tt = new ChebyshevTT(Coupled, 4, Cube(4), [9, 9, 9, 9], maxRank: 5);
            tt.Build(verbose: false);
            return tt;
        }

        double[] x = [0.3, -0.7, 0.2, 0.9];
        Assert.Equal(Build().Eval(x), Build().Eval(x));
    }

    [Fact]
    public void Roots_stay_accurate_at_high_degree()
    {
        var model = new ChebyshevApproximation((x, _) => Math.Cos(60 * x[0]), 1, Cube(1), [120]);
        model.Build(verbose: false);
        double[] expected = Enumerable.Range(-19, 38).Select(k => (k + 0.5) * Math.PI / 60).ToArray();
        double[] roots = model.Roots();
        Assert.Equal(expected.Length, roots.Length);
        for (int i = 0; i < roots.Length; i++)
            Assert.Equal(expected[i], roots[i], 1e-12);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Close_roots_on_a_narrow_domain_are_kept(bool spline)
    {
        static double F(double[] x, object? _) => (x[0] - 3.0e-10) * (x[0] - 3.5e-10) * 1e20;
        double[] roots;
        if (spline)
        {
            var model = new ChebyshevSpline(F, 1, [[0, 1e-9]], [6], [[6e-10]]);
            model.Build(verbose: false);
            roots = model.Roots();
        }
        else
        {
            var model = new ChebyshevApproximation(F, 1, [[0, 1e-9]], [6]);
            model.Build(verbose: false);
            roots = model.Roots();
        }
        Assert.Equal(2, roots.Length);
        Assert.Equal(3.0e-10, roots[0], 1e-16);
        Assert.Equal(3.5e-10, roots[1], 1e-16);
    }

    [Fact]
    public void Spline_reports_pieces_that_missed_the_threshold()
    {
        ChebyshevSpline Build(double threshold)
        {
            var spline = new ChebyshevSpline(
                (x, _) => Math.Abs(x[0] - 0.3), 1, Cube(1), knots: [[0.0]], errorThreshold: threshold, maxN: 16);
            spline.Build(verbose: false);
            return spline;
        }

        Assert.NotNull(Build(1e-10).BuildWarning);
        Assert.Null(Build(0.5).BuildWarning);
    }

    [Fact]
    public void Evaluation_points_follow_the_dense_layout_after_a_reorder()
    {
        static double F(double[] x) => x[0] + 10 * x[1] + 100 * x[2];
        double[][] domain = [[-1, 1], [0, 1], [2, 5]];
        var tt = new ChebyshevTT(F, 3, domain, [3, 4, 5]);
        tt.Build(verbose: false);
        tt = tt.Reorder([2, 0, 1]);

        double[] points = tt.GetEvaluationPoints(), dense = tt.ToDense();
        for (int i = 0; i < dense.Length; i++)
            Assert.Equal(F(points[(3 * i)..(3 * i + 3)]), dense[i], 1e-10);
    }

    [Fact]
    public void Slider_pivot_survives_a_function_that_edits_its_argument()
    {
        static double F(double[] x, object? _) { x[0] *= 2; return x[0] + x[1]; }
        var slider = new ChebyshevSlider(F, 2, Cube(2), [6, 6], [[0], [1]], [0.3, 0.2]);
        slider.Build(verbose: false);
        Assert.Equal([0.3, 0.2], slider.PivotPoint);
        Assert.Equal(1.5, slider.Eval([0.5, 0.5], [0, 0]), 1e-14);
    }

    private static ChebyshevApproximation Fit1D(Func<double, double> f, double lo, double hi, int n)
    {
        var model = new ChebyshevApproximation((x, _) => f(x[0]), 1, [[lo, hi]], [n]);
        model.Build(verbose: false);
        return model;
    }

    [Theory]
    [InlineData(1.0)]
    [InlineData(1e-12)]
    [InlineData(1e-16)]
    [InlineData(1e-200)]
    public void Roots_and_extrema_do_not_depend_on_the_size_of_the_values(double size)
    {
        Assert.Equal([0.3], Fit1D(x => size * (x - 0.3), -1, 1, 5).Roots(), (a, b) => Math.Abs(a - b) < 1e-14);

        var wave = Fit1D(x => size * Math.Sin(5 * x + 0.5), -1, 1, 24);
        double[] exact = [(-Math.PI - 0.5) / 5, -0.1, (Math.PI - 0.5) / 5];
        Assert.Equal(exact, wave.Roots(), (a, b) => Math.Abs(a - b) < 1e-12);
        Assert.Equal((Math.PI / 2 - 0.5) / 5, wave.Maximize().location, 1e-7);
    }

    [Fact]
    public void Minimum_is_found_on_a_very_wide_domain()
    {
        var (value, location) = Fit1D(x => 1e-6 * Math.Pow(x / 1e10 - 0.3, 2), 0, 1e10, 8).Minimize();
        Assert.Equal(3e9, location, 1e3);
        Assert.Equal(0, value, 1e-20);
    }

    [Fact]
    public void Minimum_of_a_constant_is_not_a_rounding_error_inside_the_domain()
    {
        for (int i = 1; i <= 20; i++)
            Assert.Equal(1, Math.Abs(Fit1D(_ => i / 7.0, -1, 1, 20).Minimize().location));
    }

    public static TheoryData<string, double> ZeroSlices
    {
        get
        {
            var data = new TheoryData<string, double>();
            foreach (string kind in new[] { "dense", "spline", "tt", "slider" })
                foreach (double size in new[] { 1e-16, 1, 1e6 })
                    data.Add(kind, size);
            return data;
        }
    }

    [Theory]
    [MemberData(nameof(ZeroSlices))]
    public void A_slice_that_is_zero_up_to_rounding_has_no_roots(string kind, double size)
    {
        for (int i = 1; i < 20; i++)
        {
            double c = 0.097 * i - 0.95;
            double F(double[] x) => size * (x[1] - c) * Math.Cos(2 * x[0] + 1);
            var at = new Dictionary<int, double> { [1] = c };
            double[] direct, sliced;
            switch (kind)
            {
                case "dense":
                    var dense = new ChebyshevApproximation((x, _) => F(x), 2, Cube(2), [20, 9]);
                    dense.Build(verbose: false);
                    (direct, sliced) = (dense.Roots(0, at), dense.Slice((1, c)).Clone().Roots());
                    break;
                case "spline":
                    var spline = new ChebyshevSpline((x, _) => F(x), 2, Cube(2), [20, 9], [[0.1], [0.2]]);
                    spline.Build(verbose: false);
                    (direct, sliced) = (spline.Roots(0, at), spline.Slice((1, c)).Roots());
                    break;
                case "tt":
                    var tt = new ChebyshevTT(F, 2, Cube(2), [20, 9]);
                    tt.Build(verbose: false);
                    (direct, sliced) = (tt.Roots(0, at), tt.Slice(1, c).Clone().Roots());
                    break;
                default:
                    var slider = new ChebyshevSlider(
                        (x, _) => size * (Math.Cos(x[1]) - Math.Cos(c)), 2, Cube(2), [20, 9], [[0], [1]], [0.1, 0.2]);
                    slider.Build(verbose: false);
                    (direct, sliced) = (slider.Roots(0, at), slider.Slice((1, c)).Roots());
                    break;
            }
            Assert.Empty(direct);
            Assert.Empty(sliced);
        }
    }

    private static double Peak(double[] x) => 1 / (1 + 25 * Math.Pow(x[0] - x[1], 2));

    private static double[] Sample(Func<double[], double> f, params int[] counts) =>
        ChebyshevApproximation.Nodes(counts.Length, Cube(counts.Length), counts).FullGrid.Select(f).ToArray();

    private static double GridError(ChebyshevTT tt, double[] exact) =>
        tt.ToDense().Zip(exact, (a, b) => Math.Abs(a - b)).Max();

    [Fact]
    public void FromValues_keeps_the_ranks_that_the_tolerance_needs()
    {
        double[] values = Sample(Peak, 30, 30);
        var tt = ChebyshevTT.FromValues(values, 2, Cube(2), [30, 30]);
        Assert.Equal(30, tt.MaxRank);
        Assert.InRange(GridError(tt, values), 0, 1e-5);
    }

    [Theory]
    [InlineData(10, true)]
    [InlineData(30, false)]
    public void Svd_warns_when_the_rank_cap_cuts_above_the_tolerance(int maxRank, bool warns)
    {
        var built = new ChebyshevTT(Peak, 2, Cube(2), [30, 30], maxRank: maxRank);
        built.Build(verbose: false, method: "svd");
        var loaded = ChebyshevTT.FromValues(Sample(Peak, 30, 30), 2, Cube(2), [30, 30], maxRank);
        Assert.Equal(warns, built.BuildWarning != null);
        Assert.Equal(warns, loaded.BuildWarning != null);
    }
}
