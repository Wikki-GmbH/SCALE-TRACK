#=
    SPDX-License-Identifier: GPL-3.0-or-later

    SCALE-TRACK

    Copyright (C) 2026 Sergey Lesnik

    This file is part of SCALE-TRACK, which is free software: you can
    redistribute it and/or modify it under the terms of the GNU General
    Public License as published by the Free Software Foundation, either
    version 3 of the License, or (at your option) any later version.
    See <http://www.gnu.org/licenses/> for details.
=#

#=
    The checks that need neither OpenFOAM nor a GPU, run as one suite.

        julia --project=. test/runtests.jl [--verbose]

    With --verbose the output of every check is printed, not only that of
    the checks that fail.

    Every check runs in its own process.  It has to: the library fixes
    `scalar` and `label` as constants when it is included, so a precision is
    chosen once per process, and it defines everything in Main, which a
    second include would collide with.  The driver therefore reports exit
    statuses rather than calling into the checks.  A check of the
    asynchronous driver runs as several processes, under the launcher of the
    MPI library that MPI.jl is configured with.

    Outputs are written to a temporary directory.  Three of the checks compare
    files they generate, and those files are not to be committed -- writing
    them outside the tree is what keeps that from happening by accident.

    The coupled comparison against the OpenFOAM reference solver is a
    separate matter and is not run here.
=#

using Test
using MPI

const ROOT = abspath(joinpath(@__DIR__, ".."))
const JULIA = Base.julia_cmd()
const VERBOSE = "--verbose" in ARGS

# Run a check as its own process, or as that many ranks if ranks is given,
# silently unless it fails or the suite runs with --verbose.  Passing
# quiet = true suppresses the output of a check whose failure is expected, so
# the suite stays readable.
# Returns true if it exited zero.
function run_check(
    script, args...; threads = nothing, ranks = nothing, quiet = false
)
    cmd = `$JULIA --project=$ROOT`
    threads === nothing || (cmd = `$JULIA --project=$ROOT --threads=$threads`)
    cmd = `$cmd $(joinpath(ROOT, script)) $(collect(args))`
    ranks === nothing || (cmd = `$(mpiexec()) -n $ranks $cmd`)

    out = IOBuffer()
    ok = success(pipeline(ignorestatus(cmd); stdout = out, stderr = out))
    if (!ok && !quiet) || VERBOSE
        println(String(take!(out)))
    end
    return ok
end

# Read a checksum file as name => rest-of-line
function read_checks(path)
    d = Dict{String, String}()
    for line in eachline(path)
        isempty(strip(line)) && continue
        name, rest = split(line, limit = 2)
        d[name] = strip(rest)
    end
    return d
end

mktempdir() do tmp

    @testset "scaleTrack" begin

        # --------------------------------------------------------- verification
        # Against analytic references and against each other, so a failure means
        # the physics or the driver is wrong, not that it changed.
        @testset "single droplet against RK4" begin
            @test run_check("test/singleDropletCheck.jl", "DP")
            @test run_check("test/singleDropletCheck.jl", "SP")
        end

        @testset "sync driver against the kernel" begin
            @test run_check("test/syncDriverCheck.jl", "DP")
            @test run_check("test/syncDriverCheck.jl", "SP")
        end

        @testset "Hilbert curve" begin
            @test run_check("test/hilbertCheck.jl")
        end

        # ----------------------------------------------------------- invariance
        # Two runs of the same thing against each other, so a failure means the
        # result depends on something it must not.
        @testset "StokesParticle, thread count" begin
            # Trajectories depend only on the frozen velocity field, so the
            # particle state must be bitwise independent of the thread count.
            # The momentum source need not be: its per-cell accumulation order
            # is not.
            serial = joinpath(tmp, "checks_serial.txt")
            nt4 = joinpath(tmp, "checks_nt4.txt")
            script = "test/threadCountCheck.jl"

            @test run_check(script, serial; threads = "1,1")
            @test run_check(script, nt4; threads = "4,1")

            if isfile(serial) && isfile(nt4)
                a, b = read_checks(serial), read_checks(nt4)
                @test keys(a) == keys(b)
                for name in sort(collect(keys(a)))
                    if name == "sumUTrans"
                        va = parse.(Float64, split(a[name]))
                        vb = parse.(Float64, split(b[name]))
                        scale = maximum(abs, va)
                        @test all(abs.(va .- vb) .<= 1e-6*max(scale, 1))
                    else
                        @test a[name] == b[name]
                    end
                end
            end
        end

        @testset "StokesParticle, tracking master count" begin
            # The masters only divide the chunks between them, so the parcel
            # state and the time have to be bitwise independent of how many
            # there are.
            oneMaster = joinpath(tmp, "checks_masters1.txt")
            twoMasters = joinpath(tmp, "checks_masters2.txt")
            script = "test/masterCountCheck.jl"

            @test run_check(script, "1", oneMaster; threads = "2,1", ranks = 2)
            @test run_check(script, "2", twoMasters; threads = "2,1", ranks = 2)

            if isfile(oneMaster) && isfile(twoMasters)
                @test read_checks(oneMaster) == read_checks(twoMasters)
            end
        end

        # ----------------------------------------------------------- regression
        # Against the one recorded checksum in the repository, so a failure
        # means the numbers moved -- either a mistake or a deliberate change
        # that has not been recorded yet.
        @testset "HumidAirDroplet, golden checksums" begin
            case = "run/buoyantHumidPimpleSTParcelFoam/freeFallCoolingEvaporation"
            golden = joinpath(ROOT, case, "checks_humid.txt")
            written = joinpath(tmp, "checks_humid.txt")

            # The checksums are single-precision sums over the whole cloud,
            # and their last digits are not reproducible across machines and
            # Julia releases, so they are compared to a relative tolerance
            # rather than bitwise.  The tasks add the sources into the cells
            # in whatever order they reach them, so the task count is fixed
            # as well.
            @test run_check(joinpath(case, "testHumidTracking.jl"), written;
                threads = 1)
            if isfile(written)
                a, b = read_checks(written), read_checks(golden)
                @test keys(a) == keys(b)
                for name in sort(collect(intersect(keys(a), keys(b))))
                    va = parse.(Float64, split(a[name]))
                    vb = parse.(Float64, split(b[name]))
                    @test isapprox(va, vb; rtol = 1e-5)
                end
            end
        end

    end

end
