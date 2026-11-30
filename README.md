<p align="center">
  <img src="media/Logo.png" alt="SCALE-TRACK" width="640">
</p>

# SCALE-TRACK

Asynchronous two-way coupled Euler-Lagrange particle tracking on heterogeneous architectures.

In a two-way coupled Euler-Lagrange simulation the two phases exchange momentum, heat and mass at every time step, and that exchange is conventionally a barrier: the Eulerian solve of a step cannot begin until the tracking of the step has delivered its sources, so the phases run one after the other and a step costs their sum.
Another issue is the load balancing: one shared decomposition has to serve both, and a split that balances the Eulerian phase does not balance the Lagrangian one, the particle cloud.
Running the tracking on GPUs settles neither, since the phases then sit on different hardware, at different speeds, and still in lockstep.

SCALE-TRACK addresses these issues.
The core of the project is its asynchronous algorithm: the Lagrangian sources, which the Eulerian phase requires, are extrapolated from the preceding steps and corrected once the tracking of the time step finishes.
The Lagrangian phase is decomposed separately from the Eulerian one, so the load of each phase can be balanced on its own.
Because the two phases run concurrently, a time step takes about as long as the slower phase rather than the sum of both.
The computational resources can therefore be divided between the phases such that both take about the same time.

The continuous phase is solved by OpenFOAM on CPUs.
The dispersed phase is tracked in Julia, on devices that may be GPUs or the CPU cores of the same machine.

<p align="center">
  <img src="media/executionTimeline.png" alt="Execution timeline of the asynchronous coupling" width="900">
</p>

Schematic execution timeline demonstrating the asynchronous algorithm.
Block sizes are not proportional to computational time.
Only the first step is synchronous.
Thereafter extrapolated and corrected sources allow the Eulerian solve of a step to proceed concurrently with the Lagrangian tracking of the same step.

The method and its validation are described in the accompanying paper.[^1]

## Capabilities

This repository holds the Lagrangian phase tracking and the machinery that joins it to OpenFOAM, including the asynchronous coupling algorithm.
The coupling is not tied to OpenFOAM: a solver drives it through two C-callable functions and shares its fields with it by pointer.
The humid-air solver is shipped beside a pure-OpenFOAM reference of the same physics, so that an asynchronous result can be compared with the same case solved synchronously in a single stack.

Two particle models come with it: `StokesParticle` (drag only) and `HumidAirDroplet` (drag, heat and vapour mass).
`StokesParticle` defines only the methods a model must have, and `HumidAirDroplet` overrides two of the fallbacks as well, so together they serve as templates for a new model; see [Adding a physics model](src/scaleTrack/README.md#adding-a-physics-model).

The tracking mesh is a uniform Cartesian cuboid: an origin, an ending and a cell count per direction.
It must replicate the mesh of the Eulerian phase solver (e.g. OpenFOAM), including its decomposition when running in parallel.
The Lagrangian phase, in contrast, is divided among the tracking masters, of which there is one per GPU, or one per node with the CPU executor, rather than one per rank.
Each master holds an equal share of the parcels in chunks; a case may lay the chunks along a space-filling curve, so that the particles of a chunk start close together.

A GPU is optional.
The executor is a property of the case (`GPU()` or `CPU()`), the GPU vendor a property of the machine.

## Performance

Test case: convection cloud chamber, 24×10⁶ cells (200×200×600).
Every result plotted in this section was produced in double precision, that is with `scalar` as `Float64` and `label` as `Int32`.
*Eulerian* is the Eulerian computation including OpenFOAM communication, *Lagrangian* is the tracking kernel alone, *total* is the wall-clock time per time step.
Weak scaling, verification against an analytical solution, and the benchmark against OpenFOAM's Lagrangian tracking are reported in the paper.[^1]

### GPU Executor

Measured with Julia 1.10, as in the paper,[^1] on nodes of one 64-core AMD EPYC 7A53 and four AMD MI250X, two cores per MPI rank, where a GPU denotes one MI250X module.

<p align="center">
  <img src="media/strongScaling_cloudChamber_24M.png" alt="Strong scaling at three particle counts" width="900">
</p>

Strong scaling at 8×10⁷, 8×10⁸ and 8×10⁹ particles, 4 to 256 GPUs.
Parallel efficiency of the Lagrangian phase:

| particles | efficiency |
|---|---|
| 8×10⁹ | 1.03 at 256 GPUs (31.2×10⁶ particles per GPU) |
| 8×10⁸ | 0.94 at 64 GPUs, 0.82 at 256 |
| 8×10⁷ | 0.89 at 8 GPUs, 0.42 at 256 |

Efficiency is governed by the number of particles per GPU rather than their total, with a practical lower bound near 1 % of the particle load a GPU can hold.
The Eulerian phase departs from ideal scaling at 768 ranks (31 200 cells per core) and sets the total beyond that point.

#### Julia Version

<p align="center">
  <img src="media/strongScaling_juliaVersions_8e9.png" alt="The 8e9 strong-scaling ladder under Julia 1.10 and 1.12" width="440">
</p>

Julia 1.12 tracks ~3× faster than 1.10 at every point of the 8×10⁹ ladder on AMD MI250X.
The improvement originates from reducing the kernel footprint: about 150 registers and 68 B of scratch against 230 and 792 B.
Parallel efficiency, the Eulerian phase and the final fields are unchanged.

### CPU Executor

<p align="center">
  <img src="media/strongScaling_cloudChamber_24M_CPU_8e9.png" alt="Strong scaling of the 8e9 cloud with the CPU executor" width="440">
</p>

Strong scaling at 8×10⁹ particles with the CPU executor, on 12 to 96 nodes of two 64-core AMD EPYC 7763 each.
The Eulerian phase runs on 96 ranks throughout, spread evenly over the nodes.
On each node every rank but the tracking master gets two cores and the master the rest, from 112 tracking tasks at 12 nodes, eight ranks a node, to 126 at 96, one rank a node.
Normalised by the tracking tasks, the parallel efficiency of the Lagrangian phase stays between 0.95 and 1.00 over the eightfold range of nodes.
The Eulerian phase, below 6 s a step, is hidden behind the tracking.

### Energy-To-Solution

Energy per time step at 8×10⁹ particles, taken from the energy Slurm records for the whole job and scaled by the fraction of the job spent time stepping.
The GPU row was measured with Julia 1.12; under 1.10 its time step is about twice as long.

| executor | node | nodes | time per step | energy per step |
|---|---|---|---|---|
| GPU | one EPYC 7A53, four MI250X | 1 | 22 s | 38 kJ |
| CPU | two EPYC 7763 | 12 to 96 | 121 to 15 s | 620 to 700 kJ |

The CPU executor needs 16 to 18 times the energy of the GPU executor for the same work.
The single GPU node is bound by its Eulerian phase on 24 ranks, so its devices are not saturated and the ratio more likely understates the difference than overstates it.
The comparison shows the trend for this case and the present state of both executors; on other hardware the ratio may differ.
Only the energy of the nodes is counted, excluding network, storage and cooling.

## Repository Layout

| Path | |
|---|---|
| `src/scaleTrack/` | tracking library (Julia); see its [README](src/scaleTrack/README.md) |
| `src/lagrangianIntermediateOpenFOAM/` | fork of OpenFOAM's intermediate Lagrangian library |
| `sol/` | solvers; `*STParcelFoam` couple to the library, `buoyantHumidPimpleParcelFoam` is the pure-OpenFOAM reference of the humid-air solver |
| `run/` | cases, each with `Allrun`; the humid cases add `Allcheck` |
| `test/` | the suite, requiring neither OpenFOAM nor a GPU, and one GPU check run by hand |

## Usage

### Requirements

| | |
|---|---|
| OpenFOAM | openfoam.com version, sourced; known to work with v2512 |
| Julia | 1.10 or newer, on `PATH` at build time; 1.12 is recommended |
| MPI | the MPI OpenFOAM was built against |
| GPU | NVIDIA (CUDA.jl) or AMD (AMDGPU.jl); optional, see [Settings](#settings) |

A solver binary records the Julia it was built against by its versioned library name (`libjulia.so.1.10`) and finds it through a baked-in RUNPATH, so changing to another minor version requires relinking rather than loading a different module.

### Environment

The repository provides a `Project.toml` listing the Julia package dependencies and their bounds.
`Manifest.toml` holds the exact versions that resolution produced and is committed, so that the environment can be reproduced.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using MPIPreferences; MPIPreferences.use_system_binary()'
```

The second command points MPI.jl at the MPI the solvers were built against and is required for parallel runs.

The manifest was resolved under Julia 1.10 and installs unchanged on 1.10, 1.12 and 1.13, so instantiating is all a build needs whichever of those is in use.
Re-resolving is the exception: the manifest pins the standard libraries of the 1.10 release, which a newer Julia cannot satisfy.
Julia 1.11 and newer look for a version-specific `Manifest-v{major}.{minor}.toml` before falling back to `Manifest.toml`, so creating an empty one for the version in use lets `Pkg.resolve`, `Pkg.add` and `Pkg.update` run and leaves the committed manifest alone.

### Building

```sh
./Allwmake
```

Precision must match across the language boundary: the fields are shared by pointer, so a build whose precision differs from the library's `scalar` and `label` corrupts data rather than failing to link.
The library defaults to single precision with 32-bit labels, which matches an OpenFOAM built with `WM_PRECISION_OPTION=SP`; against OpenFOAM's default double-precision build, the case script sets `const scalar = Float64`.

### Running

```sh
cd run/buoyantHumidPimpleSTParcelFoam/hotRoom
./Allrun      # both solvers on the same case
./Allcheck    # compares them, non-zero exit on failure
./Allclean
```

`Allcheck` locates the offset by which the asynchronous result trails the reference and scales tolerances to the peak of each series.

Two conditions apply to the rank count.
The case's `decompositions` must have an entry for it, and that split must divide the cell counts evenly.

### Settings

The library is configured in the case script, `asyncParallelTracking.jl`, by constants defined before the library is included:

| category | constant | default | |
|---|---|---|---|
| precision | `scalar`, `label` | `Float32`, `Int32` | must match the OpenFOAM build |
| backend | `gpuBackend` | `:CUDA` | `:CUDA`, `:ROCm` or `:none` |
| | `gpuAMDFlatWorkGroupSize` | detected | workgroup size the AMD tracking kernel is compiled for; 0 leaves the compiler's default |
| debug | `DebugComm` | `false` | every rank prints, including a trace of its communication |
| log | `LogCloudInterval` | `0` | time steps between two summaries of the cloud (parcel count, mass, diameter, momentum), printed as an OpenFOAM cloud reports them; 0 disables them |
| timing | `TimingNegotiationBreakdown` | `false` | splits the negotiation timing into its parts |

The debug, log and timing switches are constants because their code is compiled in only when they are on.
The coupling timers themselves always run; `saveTimingsInterval`, a keyword argument of `init_async_tracking!`, sets the time steps between two writes of them to `stats_np*` and `samples_np*`.

The executor is chosen after the include, by `executor = GPU()` or `executor = CPU()`.
With `gpuBackend = :none` neither CUDA.jl nor AMDGPU.jl is loaded, so a run on the CPU executor does not precompile a vendor package, and a case asking for `GPU()` stops with an error.

Three environment variables are read as well:

| variable | |
|---|---|
| `JULIA_NUM_THREADS` | size of Julia's default thread pool, see [Core Allocation](#core-allocation) |
| `JULIA_PROJECT` | Julia environment; defaults to the nearest `Project.toml` at or above the case directory |
| `ST_GPU_BACKEND` | GPU vendor where the case script does not set `gpuBackend`, so that one case runs on either vendor |

### Core Allocation

The solver is a single process that runs OpenFOAM and the embedded Julia together.
`JULIA_NUM_THREADS` sizes Julia's default thread pool, and the solver adds one interactive thread on top of it, which is the thread OpenFOAM itself runs on.
One rank per GPU, or one per node with the CPU executor, is the tracking master, and it spends one further thread on the loop that negotiates the Eulerian fields and answers the requests of the other masters.
That loop lets the two phases overlap, so a rank given fewer cores than it has threads makes them time-share and the asynchrony is lost.
The symptom is occasional very long steps, because a master that cannot reach its loop keeps every other master waiting.

The division of the machine between the two phases is itself a tuning parameter.
Resources moved from the Eulerian ranks to the tracking masters shorten the Lagrangian phase and lengthen the Eulerian one, and the trade runs equally in the opposite direction.
The division is best when the two phases take approximately the same time, since whatever is added to the shorter phase beyond that point is hidden behind the longer one and gains nothing.

#### GPU Tracking

On a GPU the tracking runs on the device and the host needs very little.
Two cores per rank suffice, one for OpenFOAM and one for the master loop, as in the measurements above at 24 ranks a node.
The case to avoid is a single core per rank, where the master loop cannot answer its peers until the Eulerian solve on the same core releases it.

#### CPU Tracking

With the CPU executor the tracking runs on the master's own threads, so the master occupies nearly the whole node.
Give every Eulerian-only rank two cores, leave the rest to the master, and set `JULIA_NUM_THREADS` on the master to its core count less one so that the interactive thread still has a core of its own.
Slurm applies `--cpus-per-task` uniformly to every rank, so ranks sharing a node need explicit per-rank masks through `--cpu-bind=mask_cpu` before they can be given different core counts.
A job step owns only ranks × `--cpus-per-task` cores and the masks must lie within them, so where the ranks of a node do not divide its cores evenly, the remainder stays unused.
One rank per node needs no mask, since that rank owns the node already.

### Testing

```sh
julia --project=. test/runtests.jl [--verbose]
```

Requires neither OpenFOAM nor a GPU.
Verification against analytic references, invariance checks over the thread count and the number of tracking masters, and a checksum regression; run by CI on every push together with a formatting check.
The master-count check runs two MPI ranks through the launcher of the MPI library that MPI.jl is configured with.
With `--verbose` every check prints its output, including those that pass.
`ST_GPU_BACKEND=none` skips loading CUDA.jl, which the checks do not use.
`test/gpuExecutorCheck.jl` needs a device and is run separately.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Citing

See [`CITATION.cff`](CITATION.cff); please cite the paper[^1] as well as the code.
Authorship is recorded in [`AUTHORS`](AUTHORS).

## Licence

GPL-3.0-or-later; see `LICENSE`.
`src/lagrangianIntermediateOpenFOAM` is a fork of OpenFOAM code and carries the copyright of the OpenFOAM Foundation and OpenCFD Ltd. alongside this project's.

OPENFOAM is a registered trademark of OpenCFD Limited, producer of the OpenFOAM software.
This offering is not approved or endorsed by OpenCFD Limited.

[^1]: S. Schmalfuß, S. Lesnik, H. Rusche and D. Niedermeier, *SCALE-TRACK: Asynchronous Euler-Lagrange particle tracking on heterogeneous computing architecture*, [arXiv:2603.26691](https://arxiv.org/abs/2603.26691), 2026.
