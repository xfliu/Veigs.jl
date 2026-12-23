# Regressions for yuuka-math/veigs PRs #2 and #5.  The reference spectra
# below are analytic and evaluated at 256 bits, without a float-eigenvalue
# tolerance that could hide a narrow, invalid enclosure.
#
# CORNER-CASE TAXONOMY:
#   1. right cluster extension with a nonzero-radius interval matrix.
#   2. reflected spectrum exercising the matching left extension.
#   3. smallest/largest selectors reset the consumed extreme-side flag.
#   4. tiny positive B with a nonpositive certified bound fails explicitly.
#   5. public Lehmann-Behnke rejects zero, negative, and nonfinite bounds.
#   6. uncertainty in a remote eigenvalue preserves left/right separation.
#   7. finite spectra near the Float64 limit retain finite verified bounds.

using Test, Random, LinearAlgebra
using IntervalArithmetic: interval, inf, sup
using Veigs: veigs, lehmann_behnke, VeigsRoughBoundError

Random.seed!(20260501)

@testset "upstream driver soundness regressions" begin
    @testset "cluster extension uses the outward separator endpoint" begin
        B = Matrix{Float64}(I, 3, 3)
        A = interval.(Matrix(Diagonal([1.0, 2.0, 3.0])))
        A[2, 3] = A[3, 2] = interval(-0.1, 0.1)

        # Reflecting the spectrum exchanges left and right extension.
        # Extreme selectors also exercise clearing the already-consumed
        # spectrum-extreme flag when the driver extends to a new cluster.
        for reflected in (false, true)
            Ai = reflected ? interval.(4.0 .* B) .- A : A
            for sigma in (2.0, :smallestreal, :largestreal)
                bounds, indices = veigs(Ai, B, 2, sigma)
                @test length(bounds) == length(indices)
                @test length(indices) >= 2
                @test all(i -> 1 <= i <= 3, indices)
                @test all(b -> isfinite(inf(b)) && isfinite(sup(b)), bounds)

                setprecision(BigFloat, 256) do
                    tmax = BigFloat(0.1) # the exact binary endpoint of Ai
                    for t in (-tmax, -tmax / 2, zero(tmax), tmax / 2, tmax)
                        gap = sqrt(1 + 4t^2)
                        spectrum = [BigFloat(1), (5 - gap) / 2, (5 + gap) / 2]
                        if reflected
                            spectrum = reverse(4 .- spectrum)
                        end
                        for (bound, index) in zip(bounds, indices)
                            @test BigFloat(inf(bound)) <= spectrum[index] <= BigFloat(sup(bound))
                        end
                    end
                end
            end
        end
    end

    @testset "uncertified metric scale fails before division" begin
        A = Matrix(Diagonal([1.0, 2.0, 3.0]))
        B = Matrix{Float64}(I, 3, 3)
        # rough_lower's absolute-epsilon step can produce a negative bound
        # for this positive metric.  It must not become an energy divisor.
        @test_throws VeigsRoughBoundError veigs(A, 1.0e-300 .* B, 1, :smallestreal)

        # The public lower-level entry point has the same finite-positive
        # precondition, even when the supplied matrices are well-scaled.
        for c in (0.0, -1.0, NaN, Inf, -Inf)
            @test_throws ArgumentError lehmann_behnke(
                A, B, [1.0, 2.0, 3.0], B[:, 2:2], 1.0, 3.0, c, 2, 2)
        end
    end

    @testset "induced norm preserves a narrow separator gap" begin
        B = Matrix{Float64}(I, 3, 3)
        # Only the remote eigenvalue is uncertain. Multiplying its residual
        # norm by n made the halving search miss the valid separator gap.
        for (lo, hi, sigma, exact) in (
            ([0.0, 10.0, 11.2], [2.0, 10.0, 11.2], 9.9, 10.0),
            ([-11.2, -10.0, -2.0], [-11.2, -10.0, 0.0], -9.9, -10.0),
        )
            A = interval.(Matrix(Diagonal(lo)), Matrix(Diagonal(hi)))
            bounds, indices = veigs(A, B, 1, sigma)
            @test indices == 2:2
            @test length(bounds) == 1
            @test inf(bounds[1]) <= exact <= sup(bounds[1])
        end
    end

    @testset "large finite generalized eigenvalues" begin
        A = ldexp(1.0, 1023) .* Matrix{Float64}(I, 2, 2)
        B = 4.0 .* Matrix{Float64}(I, 2, 2)
        exact = ldexp(1.0, 1021)
        for sigma in (:smallestreal, :largestreal)
            bounds, indices = veigs(A, B, 1, sigma)
            @test !isempty(indices)
            @test length(bounds) == length(indices)
            for bound in bounds
                @test isfinite(inf(bound)) && isfinite(sup(bound))
                @test inf(bound) <= exact <= sup(bound)
            end
        end
    end
end
