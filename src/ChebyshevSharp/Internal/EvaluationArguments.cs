namespace ChebyshevSharp.Internal;

internal static class EvaluationArguments
{
    internal static void ValidatePoint(double[] point, int numDimensions, string paramName = "point")
    {
        ArgumentNullException.ThrowIfNull(point, paramName);
        if (point.Length != numDimensions)
            throw new ArgumentException(
                $"{paramName} length {point.Length} must equal numDimensions={numDimensions}",
                paramName);

        for (int d = 0; d < point.Length; d++)
        {
            if (!double.IsFinite(point[d]))
                throw new ArgumentException($"{paramName}[{d}] must be finite", paramName);
        }
    }

    internal static void ValidatePointInDomain(
        double[] point,
        int numDimensions,
        double[][] domain,
        string paramName = "point")
    {
        ValidatePoint(point, numDimensions, paramName);
        ValidateDomain(domain, numDimensions, nameof(domain));

        for (int d = 0; d < point.Length; d++)
        {
            double lo = domain[d][0];
            double hi = domain[d][1];
            double value = point[d];
            if (value < lo || value > hi)
                throw new ArgumentOutOfRangeException(
                    paramName,
                    value,
                    $"{paramName}[{d}]={value} must be within domain[{d}]=[{lo}, {hi}]");
        }
    }

    internal static void ValidatePoints(double[][] points, int numDimensions, string paramName = "points")
    {
        ArgumentNullException.ThrowIfNull(points, paramName);
        for (int i = 0; i < points.Length; i++)
        {
            if (points[i] is null)
                throw new ArgumentException($"{paramName}[{i}] must not be null", paramName);
            ValidatePoint(points[i], numDimensions, $"{paramName}[{i}]");
        }
    }

    internal static void ValidatePointsInDomain(
        double[][] points,
        int numDimensions,
        double[][] domain,
        string paramName = "points")
    {
        ArgumentNullException.ThrowIfNull(points, paramName);
        ValidateDomain(domain, numDimensions, nameof(domain));
        for (int i = 0; i < points.Length; i++)
        {
            if (points[i] is null)
                throw new ArgumentException($"{paramName}[{i}] must not be null", paramName);
            ValidatePointInDomain(points[i], numDimensions, domain, $"{paramName}[{i}]");
        }
    }

    /// <summary>Check one list of coordinates per dimension and return the number of combinations.</summary>
    internal static int ValidateAxes(double[][] axes, double[][] domain)
    {
        ArgumentNullException.ThrowIfNull(axes);
        if (axes.Length != domain.Length)
            throw new ArgumentException(
                $"axes length {axes.Length} must equal numDimensions={domain.Length}", nameof(axes));
        for (int d = 0; d < axes.Length; d++)
        {
            if (axes[d] is null)
                throw new ArgumentException($"axes[{d}] must not be null", nameof(axes));
            double lo = domain[d][0], hi = domain[d][1];
            foreach (double x in axes[d])
                if (!(x >= lo && x <= hi))
                    throw new ArgumentOutOfRangeException(
                        nameof(axes), x, $"axes[{d}] must hold numbers in domain[{d}]=[{lo}, {hi}]");
        }
        return axes.Any(axis => axis.Length == 0)
            ? 0
            : TensorShape.Length(axes.Select(axis => axis.Length), "EvalGrid");
    }

    /// <summary>All <paramref name="count"/> combinations of the coordinates. The last dimension changes fastest.</summary>
    internal static double[][] GridPoints(double[][] axes, int count)
    {
        var points = new double[count][];
        for (int flat = 0; flat < count; flat++)
        {
            var point = new double[axes.Length];
            int rest = flat;
            for (int d = axes.Length - 1; d >= 0; d--)
            {
                (rest, int i) = Math.DivRem(rest, axes[d].Length);
                point[d] = axes[d][i];
            }
            points[flat] = point;
        }
        return points;
    }

    internal static void ValidateDerivativeOrder(
        int[] derivativeOrder,
        int numDimensions,
        string paramName = "derivativeOrder",
        int? maxDerivativeOrder = null)
    {
        ArgumentNullException.ThrowIfNull(derivativeOrder, paramName);
        if (derivativeOrder.Length != numDimensions)
            throw new ArgumentException(
                $"{paramName} length {derivativeOrder.Length} must equal numDimensions={numDimensions}",
                paramName);

        for (int d = 0; d < derivativeOrder.Length; d++)
        {
            int order = derivativeOrder[d];
            if (order < 0)
                throw new ArgumentOutOfRangeException(
                    paramName,
                    order,
                    $"{paramName}[{d}]={order} must be non-negative");
            if (maxDerivativeOrder is { } maxOrder && order > maxOrder)
                throw new ArgumentOutOfRangeException(
                    paramName,
                    order,
                    $"{paramName}[{d}]={order} is not supported; maximum derivative order is {maxOrder}");
        }
    }

    internal static void ValidateDerivativeOrders(
        int[][] derivativeOrders,
        int numDimensions,
        string paramName = "derivativeOrders",
        int? maxDerivativeOrder = null)
    {
        ArgumentNullException.ThrowIfNull(derivativeOrders, paramName);
        for (int i = 0; i < derivativeOrders.Length; i++)
        {
            if (derivativeOrders[i] is null)
                throw new ArgumentException($"{paramName}[{i}] must not be null", paramName);
            ValidateDerivativeOrder(
                derivativeOrders[i],
                numDimensions,
                $"{paramName}[{i}]",
                maxDerivativeOrder);
        }
    }

    private static void ValidateDomain(double[][] domain, int numDimensions, string paramName)
    {
        ArgumentNullException.ThrowIfNull(domain, paramName);
        if (domain.Length != numDimensions)
            throw new ArgumentException(
                $"{paramName} length {domain.Length} must equal numDimensions={numDimensions}",
                paramName);

        for (int d = 0; d < domain.Length; d++)
        {
            if (domain[d] is null)
                throw new ArgumentException($"{paramName}[{d}] must not be null", paramName);
            if (domain[d].Length != 2)
                throw new ArgumentException($"{paramName}[{d}] must contain [lo, hi]", paramName);
        }
    }
}
