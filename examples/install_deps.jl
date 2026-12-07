using Pkg

Pkg.activate(@__DIR__)
blocksqp = PackageSpec(path = joinpath(@__DIR__, ".."))
corleone = normpath(joinpath(@__DIR__, "..", "..", "..", "Corleone.jl"))
if isfile(joinpath(corleone, "Project.toml"))
    Pkg.develop([blocksqp, PackageSpec(path = corleone)])
else
    Pkg.develop(blocksqp)
end
Pkg.add("LuxCore")
Pkg.add("OrdinaryDiffEq")
Pkg.add("OrdinaryDiffEqTsit5")
Pkg.add("SciMLSensitivity")
Pkg.add("ComponentArrays")


Pkg.add("Optimization")
Pkg.add("OptimizationMOI")
Pkg.add("Ipopt")

Pkg.add("QPALM")

Pkg.add("DifferentiationInterface")
Pkg.add("SparseConnectivityTracer")
Pkg.add("SparseMatrixColorings")
Pkg.add("SparseArrays")
Pkg.add("ForwardDiff")
Pkg.add("Zygote")

Pkg.add("CairoMakie")
