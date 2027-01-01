using ChebyshevSharp.Tests.Helpers;

namespace ChebyshevSharp.Tests;

public class SplineNodesTests
{
    [Fact]
    public void Nodes_ReturnsCorrectProperties()
    {
        var info = ChebyshevSpline.Nodes(
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });

        Assert.NotNull(info.Pieces);
        Assert.True(info.NumPieces > 0);
        Assert.NotNull(info.PieceShape);
    }

    [Fact]
    public void Nodes_PieceCount_1D_SingleKnot()
    {
        var info = ChebyshevSpline.Nodes(
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });

        Assert.Equal(2, info.NumPieces);
        Assert.Equal(new[] { 2 }, info.PieceShape);
        Assert.Equal(2, info.Pieces.Length);
    }

    [Fact]
    public void Nodes_PieceCount_1D_MultipleKnots()
    {
        var info = ChebyshevSpline.Nodes(
            new[] { new[] { -1.0, 1.0 } }, new[] { 10 },
            new[] { new[] { -0.5, 0.0, 0.5 } });

        Assert.Equal(4, info.NumPieces);
        Assert.Equal(new[] { 4 }, info.PieceShape);
    }

    [Fact]
    public void Nodes_SubDomains_1D()
    {
        var info = ChebyshevSpline.Nodes(
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });

        // Piece 0: [-1, 0]
        TestFixtures.AssertClose(-1.0, info.Pieces[0].SubDomain[0][0]);
        TestFixtures.AssertClose(0.0, info.Pieces[0].SubDomain[0][1]);

        // Piece 1: [0, 1]
        TestFixtures.AssertClose(0.0, info.Pieces[1].SubDomain[0][0]);
        TestFixtures.AssertClose(1.0, info.Pieces[1].SubDomain[0][1]);
    }

    [Fact]
    public void Nodes_NoKnots_GivesOnePiece()
    {
        var info = ChebyshevSpline.Nodes(
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { Array.Empty<double>() });

        Assert.Equal(1, info.NumPieces);
        Assert.Equal(new[] { 1 }, info.PieceShape);
    }

    [Fact]
    public void Nodes_2D_MultiKnot()
    {
        var info = ChebyshevSpline.Nodes(
            new[] { new[] { -1.0, 1.0 }, new[] { 0.0, 2.0 } },
            new[] { 10, 10 },
            new[] { new[] { 0.0 }, new[] { 1.0 } });

        // 2 intervals in dim 0, 2 intervals in dim 1 => 4 pieces
        Assert.Equal(4, info.NumPieces);
        Assert.Equal(new[] { 2, 2 }, info.PieceShape);
    }

    [Fact]
    public void Nodes_PieceOrdering_MatchesNdIndex()
    {
        var info = ChebyshevSpline.Nodes(
            new[] { new[] { -1.0, 1.0 }, new[] { 0.0, 3.0 } },
            new[] { 8, 8 },
            new[] { new[] { 0.0 }, new[] { 1.0, 2.0 } });

        // 2 x 3 = 6 pieces
        Assert.Equal(6, info.NumPieces);
        Assert.Equal(new[] { 2, 3 }, info.PieceShape);

        // C-order: (0,0), (0,1), (0,2), (1,0), (1,1), (1,2)
        Assert.Equal(new[] { 0, 0 }, info.Pieces[0].PieceIndex);
        Assert.Equal(new[] { 0, 1 }, info.Pieces[1].PieceIndex);
        Assert.Equal(new[] { 0, 2 }, info.Pieces[2].PieceIndex);
        Assert.Equal(new[] { 1, 0 }, info.Pieces[3].PieceIndex);
        Assert.Equal(new[] { 1, 1 }, info.Pieces[4].PieceIndex);
        Assert.Equal(new[] { 1, 2 }, info.Pieces[5].PieceIndex);
    }

    [Fact]
    public void Nodes_PieceGridShape()
    {
        var info = ChebyshevSpline.Nodes(
            new[] { new[] { -1.0, 1.0 }, new[] { 0.0, 2.0 } },
            new[] { 10, 8 },
            new[] { new[] { 0.0 }, Array.Empty<double>() });

        // Each piece has 10 * 8 = 80 grid points, 2 coords each
        foreach (var piece in info.Pieces)
        {
            Assert.Equal(new[] { 10, 8 }, piece.Shape);
            Assert.Equal(80, piece.FullGrid.Length);
            Assert.All(piece.FullGrid, p => Assert.Equal(2, p.Length));
        }
    }

    [Fact]
    public void Nodes_PieceNodesInSubDomain()
    {
        var info = ChebyshevSpline.Nodes(
            new[] { new[] { -1.0, 1.0 } }, new[] { 15 },
            new[] { new[] { 0.0 } });

        // Piece 0 nodes should all be in [-1, 0]
        foreach (var pt in info.Pieces[0].FullGrid)
        {
            Assert.True(pt[0] >= -1.0 - 1e-14, $"Node {pt[0]} below lower bound");
            Assert.True(pt[0] <= 0.0 + 1e-14, $"Node {pt[0]} above upper bound");
        }

        // Piece 1 nodes should all be in [0, 1]
        foreach (var pt in info.Pieces[1].FullGrid)
        {
            Assert.True(pt[0] >= 0.0 - 1e-14, $"Node {pt[0]} below lower bound");
            Assert.True(pt[0] <= 1.0 + 1e-14, $"Node {pt[0]} above upper bound");
        }
    }

    [Fact]
    public void Nodes_DomainValidation_LoGeHi_Raises()
    {
        Assert.Throws<ArgumentException>(() =>
            ChebyshevSpline.Nodes(
                new[] { new[] { 1.0, 1.0 } }, new[] { 10 },
                new[] { Array.Empty<double>() }));
    }

    [Fact]
    public void Nodes_DuplicateKnots_Raises()
    {
        Assert.Throws<ArgumentException>(() =>
            ChebyshevSpline.Nodes(
                new[] { new[] { -1.0, 1.0 } }, new[] { 10 },
                new[] { new[] { 0.0, 0.0 } }));
    }
}
