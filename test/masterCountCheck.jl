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
    Checks that the tracking does not depend on how many tracking masters
    share the cloud.

    Runs the asynchronous driver on two ranks with the CPU executor, without
    OpenFOAM, on a frozen, seeded random velocity field.  The first argument
    makes one or both ranks tracking masters.  The cloud is the same either
    way: its chunks are numbered over all masters and each is seeded by its
    number, so the masters only divide the chunks between them.

    Written per chunk are the position and velocity sums after the first
    step and the time after the last.  A trajectory depends only on the
    frozen field, and the time only on the steps taken, so all of them have
    to be bitwise identical whatever the master count.

    Run twice and compare the two files against each other -- neither is a
    reference, so there is nothing here to keep in step with the code.

    Usage:
        mpiexec -n 2 julia --project=<root> --threads=2,1 \
            masterCountCheck.jl 1 checks_masters1.txt
        mpiexec -n 2 julia --project=<root> --threads=2,1 \
            masterCountCheck.jl 2 checks_masters2.txt
        diff checks_masters1.txt checks_masters2.txt
=#

# The library fixes the precision at include time.  Nothing here is shared
# with OpenFOAM, so the check is free to choose.
const scalar = Float64
const label = Int32

include(joinpath(@__DIR__, "../src/scaleTrack/scaleTrack.jl"))

const N_MASTERS = parse(Int, ARGS[1])
const N_CHUNKS = 4  # over the whole cloud
const N_STEPS = 5
const DT = 0.01

# The CPU executor makes one tracking master per node, so a second master on
# one machine has to be asked for.  The library lives in Main, which lets the
# check redefine the count before the ranks are set up.
count_devices_per_node(::CPU) = N_MASTERS

physics = StokesParticle(
    μᶜ = 1e-3,  # continuous phase dynamic viscosity
    ρᶜ = 1e3,   # continuous phase density
    ρᵈ = 1.0,   # disperse phase density
)

init_async_tracking!(
    CPU(), physics;
    nParcelsTotal = 40_000,
    nChunks = N_CHUNKS ÷ N_MASTERS,
    nCellsPerDirection = 20,
    origin = 0.0,
    ending = 1.0,
    decompositions = Dict(2 => (1, 1, 2)),
)

if comm.isHost && comm.member.nHosts != N_MASTERS
    error("Asked for $N_MASTERS tracking masters, got $(comm.member.nHosts)")
end

# Each rank fills its own partition only, seeded by its rank, so a master
# sees the other partitions only as the negotiation delivers them
U = reg["eulerian"][comm.jlRank].U
rand!(Random.Xoshiro(1 + comm.rank), U)
map!(u -> 2u .- 1, U, U)

# Sums of every chunk, in the column of its number in the whole cloud
quantities = ("sumX", "sumY", "sumZ", "sumU", "sumV", "sumW", "t")
sums = zeros(Float64, length(quantities), N_CHUNKS)
iChunk₀ = comm.isHost ? length(chunks)*comm.member.hostRank : 0

# The first step is synchronous: its tracking is complete when the call
# returns, and the next cannot start while this rank holds its own partition,
# which every chunk spans.  So the parcel state is read here, without racing
# the tracking.
evolve_cloud(DT)
if comm.isHost
    for (i, c) in enumerate(chunks)
        sums[1:6, iChunk₀ + i] .=
            (sum(c.X), sum(c.Y), sum(c.Z), sum(c.U), sum(c.V), sum(c.W))
    end
end

for _ in 2:N_STEPS
    evolve_cloud(DT)
end

# The time is advanced by this thread, so it is read while the tracking of the
# last step still runs
if comm.isHost
    for (i, c) in enumerate(chunks)
        sums[7, iChunk₀ + i] = c.time[1].t
    end
end

# On return of a call the tracking task has finished its communication for
# the step, so this thread may use MPI.  A chunk lives on one master only, so
# the reduction adds each sum to zeros and leaves it exact.
MPI.Reduce!(sums, +, comm.communicator; root = 0)

if comm.isMaster
    open(ARGS[2], "w") do io
        for j in 1:N_CHUNKS, (k, name) in enumerate(quantities)
            println(io, "chunk", j, "_", name, " ", sums[k, j])
        end
    end
    println("Wrote ", ARGS[2])
end
