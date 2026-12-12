# test/test_audit_regressions.jl
#
# Regression tests for the pre-submission audit (findings F1, F3, F4, F6).
#
# Exact-spectrum construction: Q = H₁₆ / 4 with H₁₆ the Sylvester Hadamard
# matrix is orthogonal with entries ±1/4, and for small dyadic diagonal D every
# entry of Q·D·Qᵀ is a short sum of dyadic numbers, computed exactly in
# Float64. The eigenvalues of the stored (dense, non-banded) matrix are
# therefore exactly the entries of D.

using Test, LinearAlgebra, Random, SparseArrays
import Veigs
using IntervalArithmetic: inf, sup, interval, isequal_interval
include(joinpath(@__DIR__, "support", "laplacian2d_dumbbell.jl"))

function _hadamard(k)
    H = reshape([1.0], 1, 1)
    for _ in 1:k
        H = [H H; H -H]
    end
    return H
end

function _exact_pencil(d::Vector{Float64}; seed = 1)
    n = length(d); @assert n == 16
    Q = _hadamard(4) ./ 4
    A = Q * Diagonal(d) * Q'
    @assert A == A'                               # exact symmetry
    @assert Q' * Q == Matrix(1.0I, n, n)          # exact orthogonality
    return A, Matrix(1.0I, n, n)
end

_contains(b, x) = inf(b) ≤ x ≤ sup(b)

@testset "audit regressions" begin

    @testset "F1. veig: every enclosure contains its exactly known eigenvalue" begin
        rng = MersenneTwister(20261117)
        spectra = Vector{Vector{Float64}}()
        push!(spectra, collect(1.0:16.0))
        # tight clusters (gaps 2^-30 and 2^-40) and a negative part
        push!(spectra, sort([-3.0, -3.0 + 2.0^-30, -1.0, 0.5, 1.0, 1.0 + 2.0^-40, 1.0 + 2.0^-39,
                             2.0, 2.0, 2.0, 4.0, 4.0 + 2.0^-30, 7.0, 8.0, 8.0 + 2.0^-20, 9.0]))
        for _ in 1:20
            push!(spectra, sort(Float64.(rand(rng, -64:64, 16)) ./ 8))   # repeats likely
        end
        n_checked = 0
        for d in spectra
            A, B = _exact_pencil(d)
            bounds, ir = Veigs.veig(A, B)
            @test ir == 1:16
            for (j, i) in enumerate(ir)
                @test _contains(bounds[j], d[i])
                n_checked += 1
            end
        end
        @test n_checked == 16 * length(spectra)
    end

    @testset "F1. certified search: count is the inertia of the certified factor" begin
        A, B = _exact_pencil(collect(1.0:16.0))
        Ai = interval.(A); Bi = interval.(B)
        for idx in (1, 5, 16), side in (:lower, :upper)
            cnt, λ, ΔM = Veigs._rough_search_certified(Ai, Bi, Float64(idx), idx; side = side)
            _, D, _, ΔM2, ok = Veigs.verified_ldl(Ai .- interval(λ) .* Bi; ldl_backend = :dense)
            neg, _, zer, F = Veigs.inertia(D)
            @test ok && !F
            @test cnt == (side === :lower ? neg : neg + zer)
            @test all(isequal_interval.(ΔM, ΔM2))  # deterministic: same factorization
        end
    end

    @testset "F3. veig endpoints are outward-rounded (non-representable quotients)" begin
        for (a, b) in ((1.0, 3.0), (2.0, 3.0), (10.0, 3.0), (1.0, 7.0), (-5.0, 9.0))
            bounds, ir = Veigs.veig(reshape([a], 1, 1), reshape([b], 1, 1))
            @test ir == 1:1
            @test BigFloat(inf(only(bounds))) ≤ BigFloat(a) / BigFloat(b) ≤ BigFloat(sup(only(bounds)))
        end
    end

    @testset "F4. veig on tridiagonal P1 pencil: no element-growth blow-up" begin
        for n in (5, 20, 60)
            K = Matrix(SymTridiagonal(fill(2.0, n), fill(-1.0, n - 1)))
            M = Matrix(SymTridiagonal(fill(4.0 / 6, n), fill(1.0 / 6, n - 1)))
            bounds, ir = Veigs.veig(K, M)
            @test ir == 1:n
            relw = [(sup(b) - inf(b)) / abs(inf(b) + sup(b)) * 2 for b in bounds]
            @test maximum(relw) < 1e-8
            # analytic spectrum of the exact pencil lies within 1e-12 relative
            θ = (1:n) .* π ./ (n + 1)
            λ = sort((2 .- 2 .* cos.(θ)) ./ ((4 .+ 2 .* cos.(θ)) ./ 6))
            @test all(inf(bounds[i]) - 1e-12 * λ[i] ≤ λ[i] ≤ sup(bounds[i]) + 1e-12 * λ[i] for i in 1:n)
        end
    end

    @testset "F6. `using LinearAlgebra, Veigs` has no exported-name clash" begin
        m = Module(:VeigsClashProbe)
        Core.eval(m, :(using LinearAlgebra, Veigs))
        r = Core.eval(m, :(verified_inertia(Diagonal([1.0, -2.0, 0.0]))))
        @test r == (1, 1, 1, false)
        @test Veigs.inertia === Veigs.verified_inertia
    end

    @testset "F8. veigs: edge separator uses a real gap (dumbbell pairs)" begin
        K, M, _, _ = laplacian2d_dumbbell(0.05, 1)            # n = 845, sparse
        ref = sort(eigvals(Symmetric(Matrix(K)), Symmetric(Matrix(M))))
        for k in (1, 3, 4, 10)
            lam, ir = Veigs.veigs(K, M, k, :smallestabs)
            @test first(ir) == 1 && length(ir) ≥ k
            relw = [(sup(l) - inf(l)) / abs(sup(l)) for l in lam]
            @test maximum(relw) < 1e-9
            # float reference eigenvalues lie within 1e-9 relative of each enclosure
            @test all(inf(lam[j]) - 1e-9 * ref[i] ≤ ref[i] ≤ sup(lam[j]) + 1e-9 * ref[i] for (j, i) in enumerate(ir))
        end
    end

    @testset "F9. veigs is deterministic (fixed Krylov start vector)" begin
        K, M, _, _ = laplacian2d_dumbbell(0.05, 1)
        l1, i1 = Veigs.veigs(K, M, 4, :smallestabs)
        l2, i2 = Veigs.veigs(K, M, 4, :smallestabs)
        @test i1 == i2
        @test all(inf(a) == inf(b) && sup(a) == sup(b) for (a, b) in zip(l1, l2))
    end

    @testset "F10. no silent densification of large sparse input" begin
        old = Veigs.DENSE_FALLBACK_MAX_N[]
        try
            Veigs.DENSE_FALLBACK_MAX_N[] = 10
            # cycle-graph adjacency (n = 12): zero diagonal, so the first pivot is zero
            # under ANY ordering and sparse unpivoted LDL must fail; the wrap-around
            # entry (1,12) keeps it off the tridiagonal path.
            nC = 12
            S = sparse(vcat(1:nC-1, 2:nC, 1, nC), vcat(2:nC, 1:nC-1, nC, 1), ones(2nC), nC, nC)
            @test_throws Veigs.VeigsLDLFailureError Veigs.verified_ldl(S)
            _, _, _, _, ok = Veigs.verified_ldl(S; ldl_backend = :dense)
            @test ok
        finally
            Veigs.DENSE_FALLBACK_MAX_N[] = old
        end
    end

    @testset "F12. veigs merges a pair whose gap is below the certifiable residual" begin
        # Pair 2, 2(1+2e-5): relative gap just above the clustering threshold 1e-5,
        # but B carries an interval radius 1e-4, so no separator can be certified
        # inside the pair. The driver must merge and still enclose, for EVERY
        # b ∈ [1-1e-4, 1+1e-4], the eigenvalue d_i / b.
        n = 300
        d = vcat([1.0, 2.0, 2.0 * (1 + 2e-5)], collect(3.0:1.0:Float64(n - 1)))
        A = spdiagm(0 => d)
        ρB = 1e-4
        B = spdiagm(0 => [interval(1 - ρB, 1 + ρB) for _ in 1:n])
        lam, ir = Veigs.veigs(A, B, 3, :smallestabs)
        @test first(ir) == 1 && last(ir) ≥ 3
        for (j, i) in enumerate(ir)
            @test inf(lam[j]) ≤ d[i] / (1 + ρB) && d[i] / (1 - ρB) ≤ sup(lam[j])
        end
    end

    @testset "F13. shift-invert Krylov converges for a stiffness/mass pencil" begin
        # Under shift-invert the Ritz values are 1/λ ≈ 1e7 here; with an
        # absolute tolerance of 1e-10 the solve used to fail and veigs fell
        # back to a dense eigensolve of the whole pencil.
        n = 10_000
        K = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(2.0, n), 1 => fill(-1.0, n - 1))
        M = spdiagm(-1 => fill(1.0 / 6, n - 1), 0 => fill(4.0 / 6, n), 1 => fill(1.0 / 6, n - 1))
        res = Veigs._try_approx_eig_krylov(K, M, 14, :smallestabs, NaN, false)
        @test res !== nothing
        θ = (1:14) .* π ./ (n + 1)
        λ = (2 .- 2 .* cos.(θ)) ./ ((4 .+ 2 .* cos.(θ)) ./ 6)
        @test res !== nothing && maximum(abs.(res[1] .- λ) ./ λ) < 1e-6
    end

    @testset "F13b. λ_min(B) seed for a FEM mass matrix is sparse and fast" begin
        n = 10_000
        M = spdiagm(-1 => fill(1.0 / 6, n - 1), 0 => fill(4.0 / 6, n), 1 => fill(1.0 / 6, n - 1))
        old = Veigs.DENSE_FALLBACK_MAX_N[]
        try
            Veigs.DENSE_FALLBACK_MAX_N[] = 100       # any dense fallback would now throw
            e = Veigs._smallest_eig_estimate(M)
            @test isfinite(e) && 1 / 3 - 1e-3 < e < 1 / 3 + 1e-3
        finally
            Veigs.DENSE_FALLBACK_MAX_N[] = old
        end
    end

    @testset "veigs(...; outer_matmul = :tight) is sound and not wider than :fast" begin
        K, M, _, _ = laplacian2d_dumbbell(0.05, 1)
        ref = sort(eigvals(Symmetric(Matrix(K)), Symmetric(Matrix(M))))
        lf, irf = Veigs.veigs(K, M, 4, :smallestabs)
        lt, irt = Veigs.veigs(K, M, 4, :smallestabs; outer_matmul = :tight)
        @test irf == irt
        for (j, i) in enumerate(irt)
            @test inf(lt[j]) - 1e-9 * ref[i] ≤ ref[i] ≤ sup(lt[j]) + 1e-9 * ref[i]
            @test sup(lt[j]) - inf(lt[j]) ≤ (sup(lf[j]) - inf(lf[j])) * (1 + 1e-6)
        end
        @test_throws ArgumentError Veigs.veigs(K, M, 1, :smallestabs; outer_matmul = :exact)
    end

    @testset "sparse interval products stay sparse (outer_matmul = :tight, Rayleigh fallback)" begin
        rng = MersenneTwister(20261118)
        n = 300
        S = sprandn(rng, n, n, 0.02) + 2I
        Ai = SparseArrays.sparse(findnz(S)[1], findnz(S)[2],
                                 [interval(x - 1e-6, x + 1e-6) for x in findnz(S)[3]], n, n)
        X = randn(rng, n, 3)
        C = Veigs._interval_matmul(Ai, X)
        @test size(C) == (n, 3)
        # two point matrices inside Ai: lower and upper endpoints, exact BigFloat products
        for Pt in (inf.(Ai), sup.(Ai))
            E = BigFloat.(Matrix(Pt)) * BigFloat.(X)
            @test all(inf.(C) .≤ E .≤ sup.(C))
        end
        v = randn(rng, n)
        cv = Veigs._interval_matmul(Ai, v)
        @test cv isa AbstractVector && length(cv) == n
        Ev = BigFloat.(Matrix(inf.(Ai))) * BigFloat.(v)
        @test all(inf.(cv) .≤ Ev .≤ sup.(cv))
        # structured interval matrix goes through the sparse path
        Ti = Tridiagonal(interval.(fill(-1.0, n - 1)), interval.(fill(2.0, n)), interval.(fill(-1.0, n - 1)))
        Tv = Veigs._interval_matmul(Ti, v)
        Et = BigFloat.(Matrix(Tridiagonal(fill(-1.0, n - 1), fill(2.0, n), fill(-1.0, n - 1)))) * BigFloat.(v)
        @test all(inf.(Tv) .≤ Et .≤ sup.(Tv))
        # memory: n = 2e5 tridiagonal pencil (a dense intermediate would need 6.4e11 bytes)
        N = 200_000
        K = spdiagm(-1 => fill(-1.0, N - 1), 0 => fill(2.0, N), 1 => fill(-1.0, N - 1))
        Ki = interval.(K); Mi = interval.(sparse(1.0I, N, N))
        w = randn(rng, N)
        Veigs._rayleigh_quotient(Ki, Mi, w[1:N])            # compile
        bytes = @allocated Veigs._rayleigh_quotient(Ki, Mi, w)
        @test bytes < 200 * 2^20
        rq = Veigs._rayleigh_quotient(Ki, Mi, w)
        Ew = BigFloat.(w); exact = sum(Ew .* (BigFloat.(K) * Ew)) / sum(Ew .^ 2)
        @test inf(rq) ≤ exact ≤ sup(rq)
        @test sup(rq) - inf(rq) ≤ 1e-10 * abs(exact)
    end

    @testset "verified_ldl residual constants are n-independent and still enclose M - LDLᵀ" begin
        tri(n, a, b) = spdiagm(-1 => fill(b, n - 1), 0 => fill(a, n), 1 => fill(b, n - 1))
        lap2(N) = (T = tri(N, 2.0, -1.0); Id = sparse(1.0I, N, N); kron(T, Id) + kron(Id, T))
        cases = (("tridiagonal", tri(60, 2.0, -1.0) - 0.0137 * tri(60, 4 / 6, 1 / 6)),
                 ("sparse", lap2(9) - 1.2345 * sparse(1.0I, 81, 81)))
        for (label, Mf) in cases, input in (:point, :interval)
            Mi = input === :point ? interval.(Mf) :
                 SparseArrays.sparse(findnz(Mf)[1], findnz(Mf)[2],
                                     [interval(prevfloat(x, 3), nextfloat(x, 3)) for x in findnz(Mf)[3]], size(Mf)...)
            L, D, pp, ΔM, ok = Veigs.verified_ldl(Mi)
            @test ok
            LB = BigFloat.(Matrix(L)); DB = BigFloat.(Matrix(D))
            R = LB * DB * transpose(LB)
            Dm = Matrix(ΔM)[pp, pp]
            for P in (input === :point ? (Mf,) : (inf.(Mi), sup.(Mi), Mf))
                E = BigFloat.(Matrix(P))[pp, pp] - R
                @test all(inf.(Dm) .≤ E .≤ sup.(Dm))
            end
        end
        # scale: the residual enclosure of the 1D pencil does not grow with n
        function nrm(n)
            M = interval.(tri(n, 2.0, -1.0) - 1e-9 * tri(n, 4 / 6, 1 / 6))
            ΔM = Veigs.verified_ldl(M)[4]
            return Veigs._nonneg_norms_up(Veigs._sup_abs_matrix(ΔM))[2]
        end
        @test nrm(100_000) ≤ 100 * eps() * 4
        @test nrm(100_000) ≤ 10 * nrm(1_000)      # γ_{3n} gave a factor ≈ 100 here
    end
    @testset "F11: sparse :largestabs / :largestreal use B" begin
        # A = diag(i − 0.7n) + coupling, B = diag(1 + i/n) + coupling: the
        # generalized eigenvalues are ≈ (i − 0.7n)/(1 + i/n), far from those
        # of A alone (B ignored gave λ_max ≈ 0.3n instead of ≈ 0.15n), and
        # the largest |λ| is at the bottom of the spectrum.
        n = 300
        A = spdiagm(-1 => fill(0.1, n - 1), 0 => collect(1.0:n) .- 0.7n, 1 => fill(0.1, n - 1))
        B = spdiagm(-1 => fill(0.05, n - 1), 0 => 1 .+ collect(1.0:n) ./ n, 1 => fill(0.05, n - 1))
        ref = eigvals(Symmetric(Matrix(A)), Symmetric(Matrix(B)))
        for sigma in (:largestabs, :largestreal)
            approx = Veigs._try_approx_eig_krylov(A, B, 3, sigma, 0.0, false)
            @test approx !== nothing
            λa, Va = approx
            want = sigma === :largestreal ? ref[end-2:end] : ref[1:3]
            @test isapprox(sort(λa), sort(want); rtol = 1e-8)
            @test isapprox(Va' * B * Va, I; atol = 1e-8)        # B-orthonormal
            λ_int, ind = veigs(A, B, 3, sigma)
            @test length(ind) ≥ 3
            @test sigma === :largestreal ? last(ind) == n : first(ind) == 1
            @test all(inf(λ_int[j]) - 1e-9 * abs(ref[i]) ≤ ref[i] ≤ sup(λ_int[j]) + 1e-9 * abs(ref[i])
                      for (j, i) in enumerate(ind))
        end
    end
end
