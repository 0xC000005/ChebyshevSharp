using BenchmarkDotNet.Attributes;
using ChebyshevSharp.Internal;

namespace ChebyshevSharp.Benchmarks;

[MemoryDiagnoser]
public class KernelBenchmarks
{
    // DCT arrays
    private double[] _dctSmall = null!;  // n=10
    private double[] _dctMedium = null!; // n=20
    private double[] _dctLarge = null!;  // n=50

    [GlobalSetup]
    public void Setup()
    {
        var rng = new Random(42);

        _dctSmall = new double[10];
        _dctMedium = new double[20];
        _dctLarge = new double[50];
        FillRandom(rng, _dctSmall);
        FillRandom(rng, _dctMedium);
        FillRandom(rng, _dctLarge);
    }

    // --- DCT-II (ChebyshevCoefficients1D) ---

    [Benchmark]
    public double[] DCT_n10() => BarycentricKernel.ChebyshevCoefficients1D(_dctSmall);

    [Benchmark]
    public double[] DCT_n20() => BarycentricKernel.ChebyshevCoefficients1D(_dctMedium);

    [Benchmark]
    public double[] DCT_n50() => BarycentricKernel.ChebyshevCoefficients1D(_dctLarge);

    private static void FillRandom(Random rng, double[] arr)
    {
        for (int i = 0; i < arr.Length; i++) arr[i] = rng.NextDouble();
    }
}
