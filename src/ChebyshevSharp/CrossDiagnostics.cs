namespace ChebyshevSharp;

/// <summary>Grid residuals of the selected TT-Cross fit. These do not bound off-grid error.</summary>
/// <param name="StopReason">tolerance, verification_failed, stagnation or sweep_limit.</param>
/// <param name="SelectionError">Relative L2 residual, or absolute L2 for zero reference norm.</param>
/// <param name="SelectionCount">Number of fixed comparison points.</param>
/// <param name="VerificationError">Residual on a separate sample, null for an exhaustive grid check.</param>
/// <param name="VerificationCount">Number of additional verification points.</param>
public sealed record CrossDiagnostics(string StopReason, double SelectionError, int SelectionCount,
    double? VerificationError, int VerificationCount);
