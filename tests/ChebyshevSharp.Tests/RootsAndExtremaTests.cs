namespace ChebyshevSharp.Tests;

public class RootsAndExtremaTests
{
    private static double[][] Cube(int d) =>
        Enumerable.Range(0, d).Select(_ => new[] { -1.0, 1.0 }).ToArray();

    [Fact]
    public void Roots_stay_accurate_at_high_degree()
    {
        var model = new ChebyshevApproximation(x => Math.Cos(60 * x[0]), Cube(1), [120]);
        model.Build();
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
        static double F(double[] x) => (x[0] - 3.0e-10) * (x[0] - 3.5e-10) * 1e20;
        double[] roots;
        if (spline)
        {
            var model = new ChebyshevSpline(F, [[0, 1e-9]], [6], [[6e-10]]);
            model.Build();
            roots = model.Roots();
        }
        else
        {
            var model = new ChebyshevApproximation(F, [[0, 1e-9]], [6]);
            model.Build();
            roots = model.Roots();
        }
        Assert.Equal(2, roots.Length);
        Assert.Equal(3.0e-10, roots[0], 1e-16);
        Assert.Equal(3.5e-10, roots[1], 1e-16);
    }

    private static ChebyshevApproximation Fit1D(Func<double, double> f, double lo, double hi, int n)
    {
        var model = new ChebyshevApproximation(x => f(x[0]), [[lo, hi]], [n]);
        model.Build();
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
    public void A_large_constant_does_not_move_the_maximum()
    {
        var model = Fit1D(x => 1e6 + 1e-3 * Math.Exp(-3 * Math.Pow(x - 0.2, 2)), -1, 1, 30);
        Assert.Equal(0.2, model.Maximize().location, 5e-6);
    }

    [Fact]
    public void Minimum_of_a_constant_is_not_a_rounding_error_inside_the_domain()
    {
        foreach (int n in new[] { 20, 64 })
            for (int i = 1; i <= 20; i++)
                Assert.Equal(1, Math.Abs(Fit1D(_ => i / 7.0, -1, 1, n).Minimize().location));
    }

    [Fact]
    public void A_piece_with_large_values_does_not_hide_the_roots_and_minima_of_the_others()
    {
        var knots = new List<double>();
        for (double knot = 0.05 * 1.5; knot < 3; knot *= 1.5)
            knots.Add(knot);
        var potential = new ChebyshevSpline(
            x => 4 * (Math.Pow(x[0], -12) - Math.Pow(x[0], -6)), [[0.05, 3]], [20], [knots.ToArray()]);
        potential.Build();

        Assert.Equal(1, Assert.Single(potential.Roots()), 1e-10);
        var (value, location) = potential.Minimize();
        Assert.Equal(-1, value, 1e-10);
        Assert.Equal(Math.Pow(2, 1.0 / 6), location, 1e-7);
    }
}
