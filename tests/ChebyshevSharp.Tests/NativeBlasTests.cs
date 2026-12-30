using ChebyshevSharp.Internal;

namespace ChebyshevSharp.Tests;

public class NativeBlasTests
{
    [Fact]
    public void RowMajorProductsLoadNativeBlasAndPreserveLayout()
    {
        double[] matrix = [1, 2, 3, 4, 5, 6];
        var vector = BarycentricKernel.MatmulLastAxis(matrix, 2, 3, [1, 0, -1]);
        var product = BarycentricKernel.MatmulLastAxisMatrixFlat(
            matrix, 2, 3, [1, 0, 0, 1, -1, 2], 2);
        Assert.Equal(new[] { -2d, -2d }, vector);
        Assert.Equal(new[] { -2d, 8d, -2d, 17d }, product);
    }
}
