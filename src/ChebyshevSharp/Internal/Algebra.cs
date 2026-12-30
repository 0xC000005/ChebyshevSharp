namespace ChebyshevSharp.Internal;

/// <summary>
/// Shared helpers for Chebyshev arithmetic operators.
/// </summary>
internal static class Algebra
{
    internal static void ValidateFiniteScalar(double scalar, string paramName)
    {
        if (!double.IsFinite(scalar))
            throw new ArgumentOutOfRangeException(paramName, scalar, $"{paramName} must be finite.");
    }

    internal static void ValidateFiniteNonZeroDivisor(double scalar, string paramName)
    {
        ValidateFiniteScalar(scalar, paramName);
        if (scalar == 0.0)
            throw new DivideByZeroException("Cannot divide a Chebyshev interpolant by zero.");
    }

    // Use a symmetric roundoff budget, limited by the smaller interval's
    // width so a large coordinate offset cannot hide a different grid.
    internal static bool SameInterval(double[] a, double[] b)
    {
        const double eps = 2.220446049250313e-16;
        double scale = Math.Max(Math.Max(Math.Abs(a[0]), Math.Abs(a[1])),
            Math.Max(Math.Abs(b[0]), Math.Abs(b[1])));
        double width = Math.Min(a[1] - a[0], b[1] - b[0]);
        double tolerance = Math.Min(8 * eps * scale, Math.Sqrt(eps) * width);
        return Math.Abs(a[0] - b[0]) <= tolerance && Math.Abs(a[1] - b[1]) <= tolerance;
    }

    /// <summary>
    /// Validate that two ChebyshevApproximation objects can be combined arithmetically.
    /// </summary>
    internal static void CheckCompatible(ChebyshevApproximation a, ChebyshevApproximation b)
    {
        ArgumentNullException.ThrowIfNull(a);
        ArgumentNullException.ThrowIfNull(b);

        if (a.GetType() != b.GetType())
            throw new InvalidOperationException(
                $"Cannot combine {a.GetType().Name} with {b.GetType().Name}; " +
                "operands must be the same type.");

        if (a.TensorValuesStorage == null)
            throw new InvalidOperationException("Left operand is not built. Call Build() first.");
        if (b.TensorValuesStorage == null)
            throw new InvalidOperationException("Right operand is not built. Call Build() first.");

        if (a.NumDimensions != b.NumDimensions)
            throw new ArgumentException(
                $"Dimension mismatch: {a.NumDimensions} vs {b.NumDimensions}");

        int[] aNNodes = a.NNodesStorage;
        int[] bNNodes = b.NNodesStorage;
        if (!aNNodes.SequenceEqual(bNNodes))
            throw new ArgumentException(
                $"Node count mismatch: [{string.Join(", ", aNNodes)}] vs [{string.Join(", ", bNNodes)}]");

        double[][] aDomain = a.DomainStorage;
        double[][] bDomain = b.DomainStorage;
        for (int d = 0; d < a.NumDimensions; d++)
        {
            if (!SameInterval(aDomain[d], bDomain[d]))
                throw new ArgumentException(
                    $"Domain mismatch at dim {d}: " +
                    $"[{aDomain[d][0]}, {aDomain[d][1]}] vs [{bDomain[d][0]}, {bDomain[d][1]}]");
        }

        if (a.MaxDerivativeOrder != b.MaxDerivativeOrder)
            throw new ArgumentException(
                $"max_derivative_order mismatch: {a.MaxDerivativeOrder} vs {b.MaxDerivativeOrder}");
    }
}
