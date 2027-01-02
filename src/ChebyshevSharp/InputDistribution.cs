namespace ChebyshevSharp;

/// <summary>
/// The distribution of one input of a model, for <c>SobolIndices()</c>. It must be continuous.
/// </summary>
/// <remarks>
/// Most continuous distributions in MathNet.Numerics have both functions:
/// <code>
/// var spot = new Normal(100, 10);
/// var input = new InputDistribution(spot.CumulativeDistribution, spot.InverseCumulativeDistribution);
/// </code>
/// </remarks>
/// <param name="Cdf">Probability that the input is at most x.</param>
/// <param name="Quantile">Inverse of <paramref name="Cdf"/>: the x below which the input falls with probability p.</param>
public sealed record InputDistribution(Func<double, double> Cdf, Func<double, double> Quantile);
