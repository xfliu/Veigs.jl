# test/test_sym_hull.jl
#
# CORNER-CASE TAXONOMY:
#   1. Dense and sparse symmetric hulls match exact scalar interval endpoints.
#   2. Asymmetric sparse patterns include the implicit zero of a missing partner.
#   3. Off-diagonal uncertainty and unequal mirrored intervals are preserved.
#   4. Empty, scalar, nonsquare and assume_symmetric inputs retain API behavior.
#   5. Large sparse banded inputs stay sparse, with linear-sized allocations.

using Test, Random, SparseArrays
using IntervalArithmetic: interval, hull, inf, sup
using Veigs: sym_hull

Random.seed!(20260501)

@testset "sym_hull" begin
    @testset "exact endpoints for asymmetric sparse patterns" begin
        M = sparse([1, 1, 2, 3, 4, 5], [1, 3, 4, 1, 2, 2],
                   [interval(4.0), interval(-0.3, 0.2), interval(2.0, 3.0),
                    interval(-0.5, 0.1), interval(1.0, 2.5), interval(7.0, 8.0)],
                   5, 5)
        H = sym_hull(M)
        Hdense = sym_hull(Matrix(M))
        @test H isa SparseMatrixCSC
        @test nnz(H) <= 2nnz(M)
        for j in 1:5, i in 1:5
            expected = hull(M[i, j], M[j, i])
            @test inf(H[i, j]) == inf(Hdense[i, j]) == inf(expected)
            @test sup(H[i, j]) == sup(Hdense[i, j]) == sup(expected)
            @test inf(H[i, j]) == inf(H[j, i])
            @test sup(H[i, j]) == sup(H[j, i])
        end
        # One side is absent from storage: the hull must include its zero.
        @test inf(H[2, 5]) == 0.0
        @test sup(H[2, 5]) == 8.0
        @test inf(H[1, 3]) == -0.5
        @test sup(H[1, 3]) == 0.2
        @test sym_hull(M; assume_symmetric = true) === M
        # Reading both patterns must not mutate the original.
        @test inf(M[5, 2]) == 7.0
        @test sup(M[2, 5]) == 0.0
    end

    @testset "shape and degenerate cases" begin
        empty_matrix = interval.(spzeros(0, 0))
        @test size(sym_hull(empty_matrix)) == (0, 0)
        @test nnz(sym_hull(empty_matrix)) == 0
        scalar = sparse([1], [1], [interval(-1.0, 2.0)], 1, 1)
        @test inf(sym_hull(scalar)[1, 1]) == -1.0
        @test sup(sym_hull(scalar)[1, 1]) == 2.0
        @test_throws DimensionMismatch sym_hull(interval.(spzeros(2, 3)))
        @test_throws DimensionMismatch sym_hull(interval.(zeros(2, 3)))
    end

    @testset "large banded sparse hull retains linear storage" begin
        n = 10_000
        M = spdiagm(0 => fill(interval(4.0), n),
                    1 => fill(interval(-0.3, 0.2), n - 1))
        sym_hull(M) # compile and warm the sparse broadcast path
        allocated = @allocated H = sym_hull(M)
        @test H isa SparseMatrixCSC
        @test nnz(H) == 3n - 2
        @test allocated < 1000n # 10 MB; a dense interval matrix needs > 2 GB
        elapsed = @elapsed sym_hull(M)
        @test elapsed < 0.5
        for i in (1, n ÷ 2, n - 1)
            @test inf(H[i, i + 1]) == inf(H[i + 1, i]) == -0.3
            @test sup(H[i, i + 1]) == sup(H[i + 1, i]) == 0.2
        end
    end
end
