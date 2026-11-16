#=
    SPDX-License-Identifier: GPL-3.0-or-later

    This file is part of SCALE-TRACK, distributed under the GNU GPL v3 or
    later.  See scaleTrack.jl or <http://www.gnu.org/licenses/> for details.

    Copyright (C) 2026 Sergey Lesnik
=#

# ROCm (AMD) backend: the vendor primitives the shared GPU executor
# dispatches to.
#
# AMD terminology maps onto the CUDA one used throughout the library as
# workitem -> thread, workgroup -> block, so "threads" and "blocks" below
# denote the workgroup size and the number of workgroups.

const Atomix = AMDGPU.Atomix
const UnsafeAtomics = AMDGPU.Device.UnsafeAtomics

# Device pointer to a scalar in global memory, used to reach a single
# component of a vector field
const ScalarPtr = Core.LLVMPtr{scalar, AMDGPU.Device.AS.Global}

GPU() = ROCmGPU()

device_count(::ROCmGPU) = length(AMDGPU.devices())
current_device(::ROCmGPU) = AMDGPU.device()
device_rng(::ROCmGPU) = AMDGPU.rocrand_rng()
synchronize_device(::ROCmGPU) = AMDGPU.synchronize()

# The device number is counted from zero, as on the CUDA side, while the AMDGPU
# device list is one based
set_device!(deviceNumber, ::ROCmGPU) =
    AMDGPU.device!(AMDGPU.devices()[deviceNumber + 1])

device_vector_type(::ROCmGPU, ::Type{T}) where {T} = ROCArray{T, 1}
device_ptr_vector_type(::ROCmGPU, ::Type{T}) where {T} =
    AMDGPU.Device.ROCDeviceVector{T, AMDGPU.Device.AS.Global}
device_convert(x, ::ROCmGPU) = AMDGPU.rocconvert(x)

# Host access to a single element of a device array
scalar_get(arr, i, ::ROCmGPU) = AMDGPU.@allowscalar arr[i]
scalar_set!(arr, i, v, ::ROCmGPU) = AMDGPU.@allowscalar arr[i] = v

# In-kernel index intrinsics and block-wide barrier
@inline thread_index(::ROCmGPU) = AMDGPU.workitemIdx().x
@inline block_index(::ROCmGPU) = AMDGPU.workgroupIdx().x
@inline block_dim(::ROCmGPU) = AMDGPU.workgroupDim().x
@inline sync_block(::ROCmGPU) = AMDGPU.sync_workgroup()

# Static shared memory (LDS).  Unlike the CUDA equivalent this is a macro, so
# the length has to reach it as a literal -- hence the Val.
@inline static_shared(::Type{T}, ::Val{N}, ::ROCmGPU) where {T, N} =
    AMDGPU.@ROCStaticLocalArray(T, N)

# Atomically accumulate into the source fields.  A vector field is addressed
# per component: ScalarVec is immutable and cannot be mutated atomically the
# straightforward way, so the component is reached through the pointer of its
# cell.  Reinterpreting the field itself is not an option here -- on a device
# array that falls back to the generic ReinterpretArray, whose padding check
# allocates and cannot be compiled for the device.
@inline function atomic_add_component!(field, cellI, comp, val, ::ROCmGPU)
    ptr = reinterpret(ScalarPtr, pointer(field, cellI))
    UnsafeAtomics.modify!(
        ptr + (comp - 1LBL)*sizeof(scalar), +, val, UnsafeAtomics.monotonic
    )
    return nothing
end

@inline function atomic_add!(field, cellI, val, ::ROCmGPU)
    UnsafeAtomics.modify!(
        pointer(field, cellI), +, val, UnsafeAtomics.monotonic
    )
    return nothing
end

# Compare-and-swap returning the value found and whether it was replaced
@inline function atomic_replace!(arr, i, expected, desired, ::ROCmGPU)
    old, success = Atomix.replace!(
        Atomix.IndexableRef(arr, (i,)), expected, desired,
        Atomix.seq_cst, Atomix.seq_cst
    )
    return old, success
end

# ROCm has atomic min/max, so no compare-and-swap loop is needed here.
# Addressing through the pointer keeps this working on shared memory too,
# where the address space differs.
@inline function atomic_min!(arr, i, val, ::ROCmGPU)
    UnsafeAtomics.modify!(pointer(arr, i), min, val, UnsafeAtomics.monotonic)
    return nothing
end

@inline function atomic_max!(arr, i, val, ::ROCmGPU)
    UnsafeAtomics.modify!(pointer(arr, i), max, val, UnsafeAtomics.monotonic)
    return nothing
end

###############################################################################
# Launch bounds
#
# A wave's register budget is the register file of its SIMD divided by the
# waves the workgroup forces onto that SIMD.  On CDNA2 and CDNA3 the file
# holds 512 registers a lane, so a kernel compiled for the default maximum of
# 1024 workitems -- sixteen wave64 over four SIMDs -- may use 128 of them and
# spills whatever else it needs.  The evolve kernel of the droplet model needs
# 230: compiled for 1024 it spills 178 vector and 140 scalar registers into
# 1216 B of scratch a thread, and the tracking runs 2.25x slower for it.
#
# What the compiler needs is the maximum workgroup size, as an attribute on
# the kernel.  HIP writes it with __launch_bounds__; AMDGPU.jl exposes no
# equivalent, so the library sets it through the one GPUCompiler hook AMDGPU
# leaves free.  Both halves have to agree: a kernel compiled for a smaller
# workgroup cannot be launched at a larger one, which is what kernel_config
# below is for.
#
# The default is deliberately narrow.  It applies to the architectures the
# effect was measured on and to the tracking kernel alone, since a kernel that
# fits its registers gains nothing and loses the larger workgroup.  Define
# gpuAMDFlatWorkGroupSize in the case script before including the library to
# try another size, or set it to 0 to leave the compiler's default in place.
const flatWorkGroupArchs = ("gfx90a", "gfx940", "gfx941", "gfx942")

const flatWorkGroupKernels = ("evolve_on_device",)

function default_flat_work_group_size()
    arch = try
        AMDGPU.HIP.gcn_arch(AMDGPU.device())
    catch
        return 0
    end
    return any(a -> startswith(arch, a), flatWorkGroupArchs) ? 256 : 0
end

if !isdefined(Main, :gpuAMDFlatWorkGroupSize)
    const gpuAMDFlatWorkGroupSize = default_flat_work_group_size()
end

if gpuAMDFlatWorkGroupSize > 0
    if pkgversion(AMDGPU) ≥ v"3"
        @warn string(
            "Launch bounds are set through a GPUCompiler hook that AMDGPU 2.x ",
            "leaves free; check that AMDGPU ", pkgversion(AMDGPU),
            " still does before relying on the tracking kernel's registers."
        )
    end

    # More specific than GPUCompiler's own method for the GCN target, which it
    # therefore has to call itself.  AMDGPU defines finish_module! and leaves
    # this one alone; were that to change, the two methods would be equally
    # specific and Julia would report the ambiguity rather than pick silently.
    function AMDGPU.GPUCompiler.finish_ir!(
        @nospecialize(job::AMDGPU.Compiler.HIPCompilerJob),
        mod::AMDGPU.LLVM.Module, entry::AMDGPU.LLVM.Function
    )
        entry = invoke(
            AMDGPU.GPUCompiler.finish_ir!,
            Tuple{
                AMDGPU.GPUCompiler.CompilerJob{
                    AMDGPU.GPUCompiler.GCNCompilerTarget
                },
                typeof(mod), typeof(entry)
            },
            job, mod, entry
        )

        name = AMDGPU.LLVM.name(entry)
        if job.config.kernel &&
            any(k -> occursin(k, name), flatWorkGroupKernels)
            push!(
                AMDGPU.LLVM.function_attributes(entry),
                AMDGPU.LLVM.StringAttribute(
                    "amdgpu-flat-work-group-size",
                    "1,$(gpuAMDFlatWorkGroupSize)"
                )
            )
        end
        return entry
    end
end

compile_kernel(f, args, ::ROCmGPU) = AMDGPU.@roc launch=false f(args...)

function kernel_config(kernel, ::ROCmGPU)
    config = AMDGPU.launch_configuration(kernel)
    threads =
        gpuAMDFlatWorkGroupSize > 0 ?
        min(config.groupsize, gpuAMDFlatWorkGroupSize) : config.groupsize
    return (threads = threads, blocks = config.gridsize)
end

# What the kernel actually got: registers held, and the scratch it spills into
# if they were not enough.  Reported at startup because a spilling kernel is
# the difference between the tracking hiding inside the Eulerian phase and
# doubling the coupling step.
function kernel_resources(kernel, ::ROCmGPU)
    attribute(a) = begin
        value = Ref{Cint}()
        AMDGPU.HIP.hipFuncGetAttribute(value, a, kernel.fun)
        Int(value[])
    end
    return (
        registers = attribute(AMDGPU.HIP.HIP_FUNC_ATTRIBUTE_NUM_REGS),
        scratch = attribute(AMDGPU.HIP.HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
        maxThreads =
        attribute(AMDGPU.HIP.HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK),
    )
end

launch_kernel!(kernel, args, threads, blocks, ::ROCmGPU) =
    kernel(args...; groupsize = threads, gridsize = blocks)
