# Veigs.jl

Verified, index-certified enclosures of eigenvalues of symmetric generalized problems `A x = λ B x`
with `B` positive definite, for dense, sparse and interval matrices.

```julia
using Pkg
Pkg.add(url = "https://github.com/xfliu/Veigs.jl", subdir = "Veigs.jl", rev = "v0.1.3")
```

```julia
using LinearAlgebra, Veigs
A = Matrix(SymTridiagonal(fill(2.0, 4), fill(-1.0, 3)))
B = Matrix{Float64}(I, 4, 4)
bounds, indices = veig(A, B)
```

Run the tests with `julia --project=. -e 'using Pkg; Pkg.test()'` (about 3 minutes).
The tutorial, API summary and known limitations are in the
[repository README](https://github.com/xfliu/Veigs.jl#readme); the design is described in
[`DESIGN.md`](DESIGN.md). Claude (Anthropic) assisted in writing and reviewing the
code, tests and documentation; the author is responsible for the content. License: MIT, see [`LICENSE`](LICENSE).
