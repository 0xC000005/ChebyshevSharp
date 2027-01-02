namespace ChebyshevSharp.Internal;

/// <summary>
/// Doubling-loop driver for ChebyshevApproximation auto-N construction.
/// Iteratively grows the worst-contributing auto-dim until ErrorEstimate is
/// below ErrorThreshold or every auto-dim has hit MaxN.
/// </summary>
internal static class AdaptiveBuild
{
    internal static void ValidateErrorThreshold(double? errorThreshold)
    {
        if (errorThreshold is { } value && (!double.IsFinite(value) || value <= 0.0))
            throw new ArgumentException(
                "errorThreshold must be finite and > 0.",
                nameof(errorThreshold));
    }

    /// <summary>
    /// Run the doubling loop on an approximation that has at least one null
    /// entry in OriginalNNodes. On return, the approximation is fully built
    /// (TensorValues populated, NNodes resolved to ints, NEvaluations and
    /// BuildTime accumulated across all iterations). If MaxN is reached
    /// before the threshold is satisfied, BuildWarning is set.
    /// The grid must also fit <paramref name="checkPoints"/> within the threshold.
    /// </summary>
    public static void RunDoublingLoop(
        ChebyshevApproximation approx, RunningTotal? progress, double[][] checkPoints)
    {
        if (approx.ErrorThreshold == null)
            throw new InvalidOperationException("RunDoublingLoop requires ErrorThreshold to be set.");
        if (!approx.OriginalNNodes.Any(n => n == null))
            throw new InvalidOperationException("RunDoublingLoop requires at least one null entry in OriginalNNodes.");

        double threshold = approx.ErrorThreshold.Value;
        int maxN = approx.MaxN;
        int numDim = approx.NumDimensions;

        // Resolve: ints stay; nulls start at 3
        var current = new int[numDim];
        for (int d = 0; d < numDim; d++)
            current[d] = approx.OriginalNNodes[d] ?? 3;

        // Auto-dim indices (where OriginalNNodes[d] == null)
        var autoDims = Enumerable.Range(0, numDim).Where(i => approx.OriginalNNodes[i] == null).ToArray();

        // The values at the caller's points serve every grid.
        var checkSw = System.Diagnostics.Stopwatch.StartNew();
        double[] checkValues = approx.Source!.Evaluate(checkPoints, progress);
        int totalEvals = checkPoints.Length;
        double totalBuildTime = checkSw.Elapsed.TotalSeconds;
        approx.BuildWarning = null;

        double[]? sampled = null;
        while (true)
        {
            // Apply current grid
            approx.NNodesStorage = (int[])current.Clone();
            approx.NodeArraysStorage = new double[numDim][];
            for (int d = 0; d < numDim; d++)
                approx.NodeArraysStorage[d] = InteriorRoots(
                    approx.DomainStorage[d][0], approx.DomainStorage[d][1], current[d]);

            approx.BuildFixedGrid(progress, sampled);
            sampled = null;
            totalEvals = checked(totalEvals + approx.NEvaluations);
            totalBuildTime += approx.BuildTime;

            double[] perDim = approx.ErrorEstimatePerDim(lastOnly: true);
            double err = perDim.Sum();
            // Seed cache so a public ErrorEstimate() call after build hits cache.
            approx.SetCachedErrorEstimate(err);

            if (err <= threshold)
            {
                var validationSw = System.Diagnostics.Stopwatch.StartNew();
                var validation = ValidationErrorPerAutoDim(
                    approx, current, autoDims, progress, checkPoints, checkValues);
                validationSw.Stop();
                totalEvals = checked(totalEvals + validation.Evaluations);
                totalBuildTime += validationSw.Elapsed.TotalSeconds;

                double[] validationPerDim = validation.PerDim;
                double validationErr = validationPerDim.Length == 0 ? 0.0 : validationPerDim.Max();
                double combinedErr = Math.Max(err, validationErr);
                approx.SetCachedErrorEstimate(combinedErr);

                if (combinedErr <= threshold)
                    break;

                err = combinedErr;
                perDim = validationPerDim;
                sampled = validation.NextValues;
            }

            // Pick the worst auto-dim not at maxN. Tie: lowest index first.
            int worstDim = PickWorstGrowableDim(perDim, autoDims, current, maxN);

            if (worstDim < 0)
            {
                approx.BuildWarning =
                    $"maxN={maxN} reached on all auto dims before errorThreshold={threshold:e2} satisfied " +
                    $"(last error={err:e3}). Increase maxN or relax errorThreshold.";
                break;
            }

            current[worstDim] = (int)Math.Min(2L * current[worstDim], maxN);
        }

        approx.NEvaluations = totalEvals;
        approx.BuildTime = totalBuildTime;
    }

    private static int PickWorstGrowableDim(double[] perDim, int[] autoDims, int[] current, int maxN)
    {
        int worstDim = -1;
        double worstErr = -1.0;
        foreach (int d in autoDims)
        {
            if (current[d] >= maxN) continue;
            if (perDim[d] > worstErr)
            {
                worstErr = perDim[d];
                worstDim = d;
            }
        }
        return worstDim;
    }

    private static double[] InteriorRoots(double lo, double hi, int n)
    {
        var roots = BarycentricKernel.MakeNodesForDim(lo, hi, n);
        if (roots[0] <= lo || roots[^1] >= hi)
            throw new ArgumentException("Adaptive grid lacks distinct interior coordinates at double precision.");
        return roots;
    }

    private static (double[] PerDim, int Evaluations, double[]? NextValues) ValidationErrorPerAutoDim(
        ChebyshevApproximation approx, int[] current, int[] autoDims, RunningTotal? progress,
        double[][] checkPoints, double[] checkValues)
    {
        var perDim = new double[current.Length];
        var orders = new int[current.Length];
        int evaluations = 0;
        double[]? nextValues = null;
        double worst = -1;

        double Residual(double[] point, double expected)
        {
            double diff = Math.Abs(expected - approx.Eval(point, orders));
            if (!double.IsFinite(diff))
                throw new ArgumentException("Adaptive validation produced a non-finite residual.");
            return diff;
        }

        // A single point does not say which axis is too coarse, so grow the smallest.
        void CheckPoint(double[] point, double expected)
        {
            double diff = Residual(point, expected);
            if (diff <= approx.ErrorThreshold) return;
            int dim = autoDims.OrderBy(d => current[d]).First();
            perDim[dim] = Math.Max(perDim[dim], diff);
            nextValues = null;
        }

        foreach (int dim in autoDims)
        {
            bool capped = current[dim] >= approx.MaxN;
            int n = current[dim];
            var bounds = approx.DomainStorage[dim];
            // At the cap, interlace the roots without sampling either boundary.
            double[] axis = capped
                ? Enumerable.Range(0, checked(n + 1)).Select(i =>
                    bounds[0] + (bounds[1] - bounds[0]) * (0.5 - 0.5 * Math.Cos(Math.PI * i / n))).ToArray()
                : InteriorRoots(bounds[0], bounds[1], (int)Math.Min(2L * n, approx.MaxN));
            if (capped)
            {
                var roots = approx.NodeArraysStorage[dim];
                axis[0] = bounds[0] + (roots[0] - bounds[0]) / 2;
                axis[^1] = bounds[1] - (bounds[1] - roots[^1]) / 2;
                // A half-gap may round back onto a boundary or an existing root.
                axis = axis.Where(x => bounds[0] < x && x < bounds[1]).Except(roots).ToArray();
                if (axis.Length == 0)
                    throw new ArgumentException("No distinct interior validation points at double precision.");
            }
            var axes = (double[][])approx.NodeArraysStorage.Clone();
            axes[dim] = axis;
            var points = SampledFunction.GridPoints(axes);
            int count = points.GetLength(0);
            // The function may overwrite the points it gets.
            var values = approx.Source!.Evaluate((double[,])points.Clone(), progress);
            evaluations = checked(evaluations + count);
            for (int i = 0; i < count; i++)
                perDim[dim] = Math.Max(perDim[dim], Residual(SampledFunction.Row(points, i), values[i]));
            if (!capped && perDim[dim] > worst)
            {
                worst = perDim[dim];
                nextValues = values;
            }
        }

        if (perDim.Max() <= approx.ErrorThreshold)
            for (int i = 0; i < checkPoints.Length; i++) CheckPoint(checkPoints[i], checkValues[i]);

        // Nested roots can alias the same mode, and a product of modes can vanish
        // on every single axis. Check two more points. Their coordinates come from square
        // roots of different primes, so that no simple combination of them is zero.
        double[] shares = Enumerable.Range(2, 10_000).Where(p => Enumerable.Range(2, p - 2).All(q => p % q != 0))
            .Take(2 * current.Length).Select(p => Math.Sqrt(p) % 1).ToArray();
        for (int index = 0; index < 2 && perDim.Max() <= approx.ErrorThreshold; index++)
        {
            // On a very narrow domain the point can round to an endpoint.
            var probe = approx.DomainStorage.Select((b, d) =>
            {
                double t = shares[index * current.Length + d];
                return Math.Clamp((1 - t) * b[0] + t * b[1], Math.BitIncrement(b[0]), Math.BitDecrement(b[1]));
            }).ToArray();
            CheckPoint(probe, approx.Source!.Evaluate(probe, progress));
            evaluations = checked(evaluations + 1);
        }
        return (perDim, evaluations, nextValues);
    }
}
