using System.Diagnostics;
using ChebyshevSharp;
using MathNet.Numerics;
using MathNet.Numerics.Integration;

#region build
var model = new ChebyshevApproximation(
    function: KnockOutCall,
    domain: [[90, 120], [0.15, 0.40], [0.00, 0.05]], // spot, volatility, rate
    nNodes: [11, 9, 5]);
model.Build(); // calls KnockOutCall 495 times

double[] market = [100, 0.25, 0.03];
double price = model.Eval(market);            // 10.3053
double delta = model.Eval(market, [1, 0, 0]); //  0.6889
double gamma = model.Eval(market, [2, 0, 0]); //  0.0077
#endregion

const double h = 0.05;
double up = KnockOutCall([100 + h, 0.25, 0.03]);
double direct = KnockOutCall(market);
double down = KnockOutCall([100 - h, 0.25, 0.03]);

Console.WriteLine("QuickStart: a one-year knock-out call, checked against the barrier every day");
Console.WriteLine();
Console.WriteLine("          model     direct");
Console.WriteLine($"Price   {price,7:F4}    {direct,7:F4}");
Console.WriteLine($"Delta   {delta,7:F4}    {(up - down) / (2 * h),7:F4}");
Console.WriteLine($"Gamma   {gamma,7:F4}    {(up - 2 * direct + down) / (h * h),7:F4}");

var random = new Random(0);
double[][] points = [.. Enumerable.Range(0, 100).Select(_ => new[]
{
    90 + 30 * random.NextDouble(), 0.15 + 0.25 * random.NextDouble(), 0.05 * random.NextDouble()
})];

var clock = Stopwatch.StartNew();
double[] exact = [.. points.Select(KnockOutCall)];
double directTime = clock.Elapsed.TotalMicroseconds / points.Length;
double largestError = points.Zip(exact, (x, value) => Math.Abs(model.Eval(x) - value)).Max();

const int repeats = 1_000_000;
clock.Restart();
for (int i = 0; i < repeats; i++)
    model.Eval(points[i % points.Length]);
double modelTime = clock.Elapsed.TotalMicroseconds / repeats;

Console.WriteLine();
Console.WriteLine($"Largest price error at {points.Length} random points: {largestError:F6}");
Console.WriteLine($"Time for one price: {directTime:F0} us direct, {modelTime:F2} us from the model");

// Strike 100, paid in one year unless the spot is at or below 85 at one of the 251 daily checks.
// Each step integrates the next day's value over the lognormal density with Gauss-Legendre points.
static double KnockOutCall(double[] x)
{
    const double strike = 100, barrier = 85;
    const int days = 252, n = 300;
    double spot = x[0], vol = x[1], rate = x[2];
    double sd = vol * Math.Sqrt(1.0 / days), drift = (rate - vol * vol / 2) / days;
    double discount = Math.Exp(-rate / days);
    var rule = new GaussLegendreRule(Math.Log(barrier), Math.Log(spot) + 6 * vol, n);
    double[] y = rule.Abscissas, w = rule.Weights;

    // One day before expiry the value is a Black-Scholes price.
    double[] value = [.. y.Select(s =>
    {
        double d = (s - Math.Log(strike) + drift) / sd;
        return Math.Exp(s) * NormalCdf(d + sd) - strike * discount * NormalCdf(d);
    })];

    double[] Weights(double from) => [.. y.Zip(w, (to, weight) =>
        discount * weight * Math.Exp(-Math.Pow((to - from - drift) / sd, 2) / 2) / (sd * Math.Sqrt(2 * Math.PI)))];

    double[][] oneDay = [.. y.Select(Weights)];
    for (int day = 0; day < days - 2; day++)
        value = [.. oneDay.Select(row => Dot(row, value))];
    return Dot(Weights(Math.Log(spot)), value);
}

static double Dot(double[] a, double[] b) => System.Numerics.Tensors.TensorPrimitives.Dot<double>(a, b);

static double NormalCdf(double z) => SpecialFunctions.Erfc(-z / Math.Sqrt(2)) / 2;
