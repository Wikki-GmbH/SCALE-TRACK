#=
    SPDX-License-Identifier: GPL-3.0-or-later

    This file is part of SCALE-TRACK, distributed under the GNU GPL v3 or
    later.  See scaleTrack.jl or <http://www.gnu.org/licenses/> for details.

    Copyright (C) 2026 Sergey Lesnik
=#

# CPU executor.  The tracking master evolves the chunks with the default-pool
# threads and works on host-side compute copies of the Eulerian fields, which
# take the role of the GPU's device copies: they decouple the tracking from
# OpenFOAM and MPI, which concurrently mutate the zero-copy shared fields.
#
# How many tracking threads a run can use follows from who else needs a core.
# The asynchronous coupling keeps one thread driving OpenFOAM, so it wants at
# most one fewer than the physical cores; the synchronous driver blocks its
# caller and can take them all.  Under MPI the ranks have to be launched
# unbound, or every thread of a rank is folded onto the one core the rank was
# pinned to.

# The CPU executor acts as a single tracking device per node: one rank per
# node becomes the tracking master and the remaining ranks only serve their
# Eulerian partitions
function count_devices_per_node(::CPU)
    return 1
end

set_device!(deviceNumber, ::CPU) = nothing

function allocate_chunk(::CPU, model, N, nSubSteps)
    T = Vector{scalar}
    return Chunk{T, Vector{Time}}(N, nSubSteps, parcel_props(model, T, N))
end

function set_time!(chunk, t, Δt, ::CPU)
    chunk.time[1] = Time(t, Δt)
end

function increment_time!(chunk, Δt, executor::CPU)
    set_time!(chunk, chunk.time[1].t + Δt, Δt, executor)
end

function default_rng(::CPU)
    return Random.default_rng()
end

# On the CPU the bounding box is computed in a separate pass after the evolve,
# so the per-particle update is a no-op here
@inline function update!(boundingBox::BoundingBox, pos, ::CPU)
    return nothing
end

# Compute the axis-aligned bounding box of a chunk with a pass over the
# position arrays.  Called after the evolve, when the positions are final.
function compute_bounding_box!(chunk, ::CPU)
    bb = chunk.boundingBox
    bb.min[1], bb.max[1] = extrema(chunk.X)
    bb.min[2], bb.max[2] = extrema(chunk.Y)
    bb.min[3], bb.max[3] = extrema(chunk.Z)
    return nothing
end

# Atomically accumulate into the source fields, the host counterpart of what
# the backends provide for their devices.  Reached through the pointer of the
# cell for the same reason: a vector field is a vector of an immutable, which
# cannot be mutated atomically the straightforward way, so the component is
# addressed by offset from the cell.  Monotonic ordering is enough, since the
# accumulation is a sum and nothing is published through these writes.
const HostScalarPtr = Ptr{scalar}

@inline function atomic_add_component!(field, cellI, comp, val, ::CPU)
    GC.@preserve field begin
        ptr = reinterpret(HostScalarPtr, pointer(field, cellI))
        Core.Intrinsics.atomic_pointermodify(
            ptr + (comp - 1LBL)*sizeof(scalar), +, val, :monotonic
        )
    end
    return nothing
end

@inline function atomic_add!(field, cellI, val, ::CPU)
    GC.@preserve field begin
        Core.Intrinsics.atomic_pointermodify(
            pointer(field, cellI), +, val, :monotonic
        )
    end
    return nothing
end

# Evolve the particles of a chunk on the CPU.  The particle range is split
# among the default-pool threads; every task reads the carrier fields of
# eulerianArr, which holds one Eulerian container per Lagrangian partition, and
# accumulates its sources atomically into those same containers, as the device
# kernel does with the threads of a block.
#
# A private set of source fields per task would make the accumulation a plain
# add, but it costs nTasks copies of the source fields of every partition,
# which with a thread per core outweighs the parcels themselves and has to be
# cleared every step.
#
# On the first call taskThreadIds may be passed to record which OS thread
# each task lands on.
function evolve_chunk!(
    chunk, model, eulerianArr, mesh, executor::CPU, nTasks;
    taskThreadIds = nothing
)
    nSteps = chunk.nSubSteps
    ΔtP = chunk.time[1].Δt / nSteps

    if nTasks == 1
        @inbounds for i = 1LBL:chunk.N
            evolve_particle!(
                chunk, model, eulerianArr, i, ΔtP, mesh, nSteps, executor
            )
        end
        return nothing
    end

    @sync for tid in 1:nTasks
        Threads.@spawn :default begin
            if !isnothing(taskThreadIds)
                taskThreadIds[tid] = Threads.threadid()
            end
            iBegin = div(chunk.N*(tid - 1), nTasks) + 1
            iEnd = div(chunk.N*tid, nTasks)
            @inbounds for i = iBegin:iEnd
                evolve_particle!(
                    chunk, model, eulerianArr, i, ΔtP, mesh, nSteps, executor
                )
            end
        end
    end
    return nothing
end

###############################################################################
# Hooks of the asynchronous tracking master

# Host-side compute copies of the Eulerian fields, and the number of tasks a
# chunk's particle range is split over
struct CPUMasterState{E}
    compute::Vector{E}
    nTasks::Int
end

function master_state(chunks, model, eulerian, mesh, comm, ::CPU)
    # One default thread is left free for the master's own task, which
    # negotiates the Eulerian fields and answers the requests of the other
    # masters.  That negotiation is a spin on a non-blocking consensus, so it
    # completes only once every master has been scheduled; with each of them
    # tracking on every thread it is not, and the ranks wait on each other
    # instead of overlapping the tracking with the Eulerian solve.
    nTasks = max(1, Threads.nthreads(:default) - 1)
    E = host_eulerian_type(model)

    # Host copies that own the Eulerian fields during the tracking.  The tasks
    # share them and accumulate into them atomically, so no state is kept or
    # cleared per task.
    compute = Vector{E}(undef, comm.size)
    for i in eachindex(compute)
        compute[i] = E(eulerian[i].N)
    end

    println(
        "CPU tracking master: ", length(chunks), " chunks evolved by ",
        nTasks, " default-pool tasks"
    )
    state = CPUMasterState(compute, nTasks)
    reg["masterState"] = state
    return state
end

# Clear the sources the next evolve accumulates into.  Only the compute copies
# hold any: one set for the master, not one per task, so this is the Eulerian
# fields themselves rather than a multiple of them.
function reset_sources!(state::CPUMasterState, ::CPU)
    for ce in state.compute
        reset_sources!(ce)
    end
    return nothing
end

function init_bounding_boxes!(
    chunks, model, state, mesh, control, comm, executor::CPU
)
    for chunk in chunks
        compute_bounding_box!(chunk, executor)
        determine!(
            comm.member.requiredEulerianRanks,
            chunk.boundingBox,
            mesh,
            control
        )
    end
    return nothing
end

function evolve_all_chunks!(
    chunks, model, state, mesh, control, comm, executor::CPU
)
    for chunk in chunks
        evolve_chunk!(
            chunk, model, state.compute, mesh, executor, state.nTasks
        )
        compute_bounding_box!(chunk, executor)
        determine!(
            comm.member.requiredEulerianRanks,
            chunk.boundingBox,
            mesh,
            control
        )
    end
    return nothing
end

###############################################################################
# Synchronous (blocking) evolve used by the sync driver

# Evolve a chunk synchronously.  The synchronous driver has a single Eulerian
# partition and clears its sources before calling, so the tasks accumulate
# straight into it, atomically, as they do under the asynchronous driver.
function sync_evolve!(chunk, model, eulerian, mesh, Δt, executor::CPU)
    increment_time!(chunk, Δt, executor)

    nTasks = Threads.nthreads(:default)

    # A one-element container array, indexed by the single partition.  Cached
    # so the hot path allocates nothing; rebuilt when the Eulerian container
    # changes, since each initialization allocates a fresh one.
    firstCall =
        !haskey(reg, "syncEulerianArr") ||
            get(reg, "syncEulerianSrc", nothing) !== eulerian
    if firstCall
        reg["syncEulerianArr"] = [eulerian]
        reg["syncEulerianSrc"] = eulerian
    end
    eulerianArr = reg["syncEulerianArr"]

    if nTasks == 1
        evolve_chunk!(chunk, model, eulerianArr, mesh, executor, nTasks)
        return nothing
    end

    # On the first call record which OS thread each task lands on: the tasks
    # are spawned to the :default pool and must never run on the interactive
    # thread that drives OpenFOAM (the caller of evolve_cloud)
    taskThreadIds = firstCall ? zeros(Int, nTasks) : nothing

    evolve_chunk!(
        chunk, model, eulerianArr, mesh, executor, nTasks; taskThreadIds
    )

    if !isnothing(taskThreadIds)
        callerId = Threads.threadid()
        println(
            "Threaded tracking: caller on thread ", callerId, " (pool :",
            Threads.threadpool(), "), ", nTasks,
            " tracking tasks on threads ", taskThreadIds, " (pool :default)"
        )
        # With an interactive thread present, no tracking task may land on
        # it.  Without one the calling thread belongs to the default pool and
        # may legitimately run a task while the caller blocks.
        if Threads.threadpool() == :interactive && callerId in taskThreadIds
            error(
                "Tracking task scheduled on the thread driving OpenFOAM"
            )
        end
    end
    return nothing
end
