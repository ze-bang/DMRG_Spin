"""
DMRGSuiteJL: the ITensorMPS backend of dmrg_suite.

Reads the suite's ModelSpec JSON (`dmrg_suite.model/1`), builds the Hamiltonian as an ITensors OpSum/MPO, and runs
two-site DMRG (ground state, or the lowest state of an S^z sector) and TDVP (real time) on the CPU or, once the
driver has loaded CUDA.jl and called `use_gpu!`, on an NVIDIA GPU (dense or U(1) block-sparse tensors). Results go
back to the Python backend as JSON, or into the suite's HDF5 schema `dmrg_suite.result/1` when the driver runs a job
standalone (`write_result_h5`).

Conventions (fenced by tests/test_s4.py against the suite's dense ED):
- spin matrices with hbar = 1 (Sz = +-1/2 for S = 1/2, not Pauli matrices); Sx = (S+ + S-)/2, Sy = (S+ - S-)/(2i);
  Id factors are dropped (an Id-only term is a constant added to the energy);
- a term is c * op_1[site_1] op_2[site_2] ... and the rightmost factor acts first; several factors on one site are
  multiplied into one operator in that order (spin 1/2 only; spin 1 refuses them);
- ModelSpec site k (0-based) is MPS site k + 1; local state 1 is S^z = +S (ITensors "Up");
- `Schedule.cutoff` is on singular values (TeNPy's svd_min); ITensors' `cutoff` bounds the total discarded weight, so
  the backend passes cutoff^2;
- the model hash is the SHA-256 of the spec file's bytes, equal to `ModelSpec.hash()` for files written by
  `ModelSpec.save` (canonical JSON).
"""
module DMRGSuiteJL

using ITensors, ITensorMPS
using LinearAlgebra, Printf, Random
import Adapt
import JSON3
import HDF5      # always qualified: CUDA.jl exports `attributes` too (unqualified, a GPU run crashes at its first write)
import SHA
import Dates

export run_job, read_spec, build_hamiltonian, use_gpu!, write_result_h5

const MODEL_SPEC = "dmrg_suite.model/1"
const RESULT_SCHEMA = "dmrg_suite.result/1"
const CTOL = 1e-14
const ROOT = dirname(@__DIR__)                   # dmrg_suite/backends/itensors
const SUITE = dirname(dirname(ROOT))             # dmrg_suite (the Python package)
const REPO = dirname(SUITE)

struct Unsupported <: Exception
    msg::String
end
Base.showerror(io::IO, e::Unsupported) = print(io, "Unsupported: ", e.msg)

# ---- device ---------------------------------------------------------------------------------------------------------

"""Where tensors live. `map` moves an ITensor to the device, `sync` waits for queued device work (wall times),
`mem_used` returns the bytes the device has given out (total - available: on the GPU this counts CUDA.jl's memory
pool, which keeps freed blocks cached, so it grows towards the whole device and is not what DMRG needs), `pool_used`
the bytes of that pool in use (live arrays and garbage the Julia GC has not yet freed; -1 on the CPU or if CUDA.jl
cannot say), `info` describes it."""
Base.@kwdef mutable struct Device
    name::String = "cpu"
    map::Function = identity
    sync::Function = () -> nothing
    mem_used::Function = () -> -1
    pool_used::Function = () -> -1
    info::Function = () -> Dict{String,Any}("name" => "cpu")
    array_type::Any = Array
end
const DEVICE = Ref(Device())

"""Run on the GPU from now on. `CUDA` is the CUDA.jl module, loaded by the driver (`using CUDA`). The device map is
Adapt to CuArray, which keeps the element type (CUDA.jl's `cu` converts to single precision); it is checked here
on a test tensor."""
function use_gpu!(CUDA::Module)
    CUDA.functional() || error("no usable GPU (CUDA.functional() is false)")
    devmap = x -> Adapt.adapt(CUDA.CuArray, x)
    for T in (Float64, ComplexF64)
        t = devmap(random_itensor(T, Index(2), Index(3)))
        d = ITensors.NDTensors.data(ITensors.storage(t))
        (d isa CUDA.CuArray && eltype(d) == T) || error("device map gave $(typeof(d)) for $T")
    end
    mem() = safe(() -> Int(CUDA.total_memory()) - Int(CUDA.available_memory()), -1)
    pool() = safe(() -> Int(CUDA.used_memory()), -1)
    info() = Dict{String,Any}("name" => safe(() -> CUDA.name(CUDA.device()), "?"),
                              "total_memory_bytes" => safe(() -> Int(CUDA.total_memory()), -1),
                              "cuda_jl" => string(pkgversion(CUDA)), "runtime" => safe(() -> string(CUDA.runtime_version()), "?"),
                              "driver" => safe(() -> string(CUDA.driver_version()), "?"),
                              "visible_devices" => get(ENV, "CUDA_VISIBLE_DEVICES", ""))
    DEVICE[] = Device(name = "gpu", map = devmap, sync = () -> CUDA.synchronize(), mem_used = mem, pool_used = pool,
                      info = info, array_type = CUDA.CuArray)
    return DEVICE[]
end

"f(), or `default` if it throws (device queries whose names moved between CUDA.jl versions)."
function safe(f, default)
    try
        return f()
    catch
        return default
    end
end

todevice(t::ITensor) = DEVICE[].map(t)
todevice(M::MPS) = MPS([todevice(t) for t in M.data], M.llim, M.rlim)
todevice(M::MPO) = MPO([todevice(t) for t in M.data], M.llim, M.rlim)
tocpu(t::ITensor) = Adapt.adapt(Array, t)
tocpu(M::MPS) = DEVICE[].name == "cpu" ? M : MPS([tocpu(t) for t in M.data], M.llim, M.rlim)
tocpu(M::MPO) = DEVICE[].name == "cpu" ? M : MPO([tocpu(t) for t in M.data], M.llim, M.rlim)

"The storage type of the first tensor (checks that the device map held: CuArray on the GPU, Array on the CPU)."
storage_kind(M) = string(typeof(ITensors.NDTensors.data(ITensors.storage(M[1]))))

# ---- ModelSpec --------------------------------------------------------------------------------------------------------

"""A ModelSpec in canonical form: terms [(c, [(op, site)])] with op in Sz, Sp, Sm, sites 1-based and distinct within a
term, sorted; equal terms merged; |c| < 1e-14 dropped; `constant` the Id-only part."""
struct Spec
    N::Int
    S::Float64
    terms::Vector{Tuple{ComplexF64,Vector{Tuple{String,Int}}}}
    constant::ComplexF64
    name::String
    hash::String
    json::String
end

const HALF = Dict("Sz" => ComplexF64[0.5 0; 0 -0.5], "Sp" => ComplexF64[0 1; 0 0], "Sm" => ComplexF64[0 0; 1 0])

"""Factors on one site, multiplied in written order (the rightmost acts first), as a combination of Id, Sz, Sp, Sm
(spin 1/2: P = a Id + b Sz + c Sp + d Sm with a = (P11 + P22)/2, b = P11 - P22, c = P12, d = P21)."""
function merge_half(ops::Vector{String})
    P = Matrix{ComplexF64}(I, 2, 2)
    for o in ops
        P = P * HALF[o]
    end
    return [(complex((P[1, 1] + P[2, 2]) / 2), "Id"), (P[1, 1] - P[2, 2], "Sz"), (P[1, 2], "Sp"), (P[2, 1], "Sm")]
end

function parse_coef(c)
    c isa AbstractVector && return complex(Float64(c[1]), Float64(c[2]))
    return complex(Float64(c))
end

"""Read a ModelSpec (a path, a JSON string, or a parsed Dict) into canonical form."""
function read_spec(src::AbstractString)
    text = isfile(src) ? read(src, String) : src
    return read_spec(JSON3.read(text, Dict{String,Any}), text)
end

function read_spec(d::AbstractDict, text::AbstractString = JSON3.write(d))
    get(d, "spec", nothing) == MODEL_SPEC || error("not a $MODEL_SPEC document (spec = $(get(d, "spec", nothing)))")
    get(d, "bc", "finite") == "finite" || throw(Unsupported("itensors: finite MPS only (infinite MPS run on tenpy)"))
    sites = get(d, "sites", Dict{String,Any}("type" => "spin", "S" => 0.5))
    get(sites, "type", "spin") == "spin" || throw(Unsupported("itensors: spin sites only"))
    S = Float64(get(sites, "S", 0.5))
    S in (0.5, 1.0) || throw(Unsupported("itensors: S = $S (1/2 and 1 only)"))
    N = Int(d["N"])
    acc = Dict{Vector{Tuple{String,Int}},ComplexF64}()
    expand = Dict("Sx" => [(0.5 + 0im, "Sp"), (0.5 + 0im, "Sm")], "Sy" => [(-0.5im, "Sp"), (0.5im, "Sm")])
    for t in d["terms"]
        c = parse_coef(t["c"])
        partial = [(c, Tuple{String,Int}[])]
        for f in t["ops"]
            o, s = String(f[1]), Int(f[2])
            0 <= s < N || error("site $s out of range for N = $N")
            o in ("Sz", "Sp", "Sm", "Sx", "Sy", "Id") || error("unknown operator $o")
            o == "Id" && continue
            choices = get(expand, o, [(1.0 + 0im, o)])
            partial = [(pc * fc, vcat(pl, [(oo, s + 1)])) for (pc, pl) in partial for (fc, oo) in choices]
        end
        for (pc, pl) in partial
            key = sort(pl; by = x -> x[2], alg = MergeSort)     # stable: factors on one site keep their order
            for (mc, mops) in merge_sites(key, S)
                acc[mops] = get(acc, mops, 0.0im) + pc * mc
            end
        end
    end
    constant = pop!(acc, Tuple{String,Int}[], 0.0im)
    terms = [(c, k) for (k, c) in acc if abs(c) > CTOL]
    sort!(terms; by = t -> ([s for (_, s) in t[2]], [o for (o, _) in t[2]]))
    hash = bytes2hex(SHA.sha256(text))
    return Spec(N, S, terms, constant, String(get(d, "name", "")), hash, String(text))
end

"""Expand the same-site factors of one sorted term: [(coefficient, ops with distinct sites)]."""
function merge_sites(key::Vector{Tuple{String,Int}}, S::Float64)
    out = [(1.0 + 0im, Tuple{String,Int}[])]
    i = 1
    while i <= length(key)
        j = i
        while j < length(key) && key[j + 1][2] == key[i][2]
            j += 1
        end
        s = key[i][2]
        if j == i
            out = [(c, vcat(ops, [key[i]])) for (c, ops) in out]
        else
            S == 0.5 || throw(Unsupported("itensors: several factors on one site need spin 1/2 (reduce them in the spec)"))
            parts = [(a, o) for (a, o) in merge_half([key[k][1] for k in i:j]) if abs(a) > CTOL]
            out = [(c * a, o == "Id" ? ops : vcat(ops, [(o, s)])) for (c, ops) in out for (a, o) in parts]
        end
        i = j + 1
    end
    return out
end

isreal_spec(spec::Spec) = all(abs(imag(c)) <= CTOL for (c, _) in spec.terms)

"S^z of every term changes by zero (needed for U(1) quantum numbers)."
conserves_sz(spec::Spec) = all(sum((o == "Sp" ? 1 : o == "Sm" ? -1 : 0) for (o, _) in ops) == 0 for (_, ops) in spec.terms)

const ITNAME = Dict("Sz" => "Sz", "Sp" => "S+", "Sm" => "S-")
sitetype(S) = S == 0.5 ? "S=1/2" : "S=1"

function make_sites(spec::Spec; conserve_sz::Bool)
    return siteinds(sitetype(spec.S), spec.N; conserve_qns = conserve_sz)
end

function opsum(spec::Spec)
    real_model = isreal_spec(spec)
    os = OpSum()
    for (c, ops) in spec.terms
        args = Any[real_model ? real(c) : c]
        for (o, s) in ops
            push!(args, ITNAME[o], s)
        end
        os += Tuple(args)
    end
    return os
end

"The MPO of the spec's terms (without the constant) on `sites` (CPU)."
build_hamiltonian(spec::Spec, sites) = MPO(opsum(spec), sites)

"""The dense matrix of H (constant included) in the suite's ED basis: row/column index = sum_k m_k d^k (k 0-based),
m = 0 for S^z = +S. For the translator test (N <= 8)."""
function dense_hamiltonian(spec::Spec)
    spec.N <= 8 || error("dense_hamiltonian: N = $(spec.N) > 8")
    sites = make_sites(spec; conserve_sz = false)
    H = build_hamiltonian(spec, sites)
    T = H[1]
    for k in 2:spec.N
        T *= H[k]
    end
    A = Array(T, [s' for s in sites]..., sites...)
    D = dim(sites[1])^spec.N
    M = reshape(complex.(A), D, D) + spec.constant * I
    return M
end

# ---- states -------------------------------------------------------------------------------------------------------

# id => (; psi, H, spec, sites, sector, symmetry): only the latest MAX_STATES are kept (one state at chi 4096 on 48
# sites is 25 GB), and ground_state drops them all before it starts (clear_states, default true)
const STATES = Dict{Int,Any}()
const MAX_STATES = Ref(1)
const NEXT_ID = Ref(0)

function keep_state!(st)
    NEXT_ID[] += 1
    STATES[NEXT_ID[]] = st
    for k in sort(collect(keys(STATES)))
        length(STATES) <= MAX_STATES[] && break
        delete!(STATES, k)
    end
    return NEXT_ID[]
end

function state_names(spec::Spec, sz)
    length(sz) == spec.N || error("init has $(length(sz)) S^z values for $(spec.N) sites")
    names = spec.S == 0.5 ? Dict(0.5 => "Up", -0.5 => "Dn") : Dict(1.0 => "Up", 0.0 => "Z0", -1.0 => "Dn")
    return [haskey(names, Float64(z)) ? names[Float64(z)] : error("init: S^z = $z not allowed for S = $(spec.S)")
            for z in sz]
end

# ---- per-sweep records ----------------------------------------------------------------------------------------------

const AbstractObserver = isdefined(ITensorMPS, :AbstractObserver) ? ITensorMPS.AbstractObserver : ITensors.AbstractObserver

mutable struct SweepRecorder <: AbstractObserver
    maxerr::Float64
    t0::Float64
    t_start::Float64
    constant::Float64
    chis::Vector{Int}
    budget::Float64             # wall budget in s (Inf: none)
    rows::Vector{Dict{String,Any}}
    peak_mem::Int
    held::Int                   # largest state_env_bytes of the current sweep (-1: not measured)
    peak_held::Int
    stopped::Bool
    ent::Bool                   # record entropies per sweep (job key entanglement.per_sweep)
    cur_vn::Dict{Int,Float64}   # bond => entropy seen by the current sweep's right-to-left half
    cur_r2::Dict{Int,Float64}
    ent_rows::Vector{Dict{String,Any}}
end
SweepRecorder(constant, chis, budget; ent::Bool = false) =
    SweepRecorder(0.0, time(), time(), constant, chis, budget, Dict{String,Any}[], -1, -1, -1, false, ent,
                  Dict{Int,Float64}(), Dict{Int,Float64}(), Dict{String,Any}[])

"""Bytes in the stored elements of `t` (block-sparse: the stored blocks only); 0 for an ITensor without indices (an
environment not built yet), -1 if the storage cannot be read."""
function stored_bytes(t::ITensor)
    isempty(inds(t)) && return 0
    return safe(() -> length(ITensors.NDTensors.data(ITensors.storage(t))) * sizeof(eltype(t)), -1)
end

"""Bytes held by DMRG's persistent data at one bond: the MPS, the MPO and the environment tensors of the projected
operator `PH` (-1 if one cannot be read). The two-site step's Krylov vectors and SVD workspace come on top. This is
the memory DMRG needs, unlike the device memory given out (`Device.mem_used`), which includes the pool's cache.
`PH.LR` has unassigned slots for environments not built yet (splatting it throws UndefRefError: dev check on cb9bed8)."""
function state_env_bytes(psi::MPS, PH)
    hasproperty(PH, :LR) || return -1
    ts = ITensor[psi.data...]
    LR = PH.LR
    for i in eachindex(LR)
        isassigned(LR, i) && push!(ts, LR[i])
    end
    hasproperty(PH, :H) && append!(ts, PH.H.data)
    b = 0
    for t in ts
        x = stored_bytes(t)
        x < 0 && return -1
        b += x
    end
    return b
end

function ITensorMPS.measure!(o::SweepRecorder; kwargs...)
    spec = get(kwargs, :spec, nothing)
    spec === nothing || (o.maxerr = max(o.maxerr, Float64(truncerror(spec))))
    psi, PH = get(kwargs, :psi, nothing), get(kwargs, :projected_operator, nothing)
    (psi isa MPS && PH !== nothing) && (o.held = max(o.held, safe(() -> state_env_bytes(psi, PH), -1)))
    # per-sweep entropies: the spectrum of bond b as the right-to-left half sweep leaves it (the eigenvalues of the
    # reduced density matrix that replacebond! kept; with a mixer on, those of the perturbed one)
    if o.ent && spec !== nothing && get(kwargs, :half_sweep, 0) == 2 && spec.eigs !== nothing
        b = Int(kwargs[:bond])
        o.cur_vn[b], o.cur_r2[b] = entropies_of(Float64.(Array(spec.eigs)))
    end
    return nothing
end

function ITensorMPS.checkdone!(o::SweepRecorder; kwargs...)
    DEVICE[].sync()
    t = time()
    psi = kwargs[:psi]
    sw = Int(kwargs[:sweep])
    mem = DEVICE[].mem_used()
    o.peak_mem = max(o.peak_mem, mem)
    o.peak_held = max(o.peak_held, o.held)
    push!(o.rows, Dict{String,Any}("sweep" => sw, "energy" => real(kwargs[:energy]) + o.constant,
                                   "max_discarded_weight" => o.maxerr, "chi" => maxlinkdim(psi), "wall_s" => t - o.t0,
                                   "device_mem_bytes" => mem, "state_env_bytes" => o.held,
                                   "pool_used_bytes" => DEVICE[].pool_used()))
    if o.ent
        nb = length(psi) - 1
        vn = [get(o.cur_vn, b, NaN) for b in 1:nb]
        push!(o.ent_rows, Dict{String,Any}("sweep" => sw, "S_vn" => vn, "S_renyi2" => [get(o.cur_r2, b, NaN) for b in 1:nb]))
        o.rows[end]["S_vn_mid"] = vn[max(1, length(psi) ÷ 2)]
        empty!(o.cur_vn)
        empty!(o.cur_r2)
    end
    o.maxerr = 0.0
    o.held = -1
    o.t0 = t
    if isfinite(o.budget) && sw < length(o.chis)
        last = o.rows[end]
        pred = last["wall_s"] * (o.chis[sw + 1] / max(last["chi"], 1))^3
        if t - o.t_start + pred > o.budget
            o.stopped = true
            return true
        end
    end
    return false
end

"""Chi stages (the suite's `Schedule`: `stage_E_tol`, `stage_mixer_sweeps`; or the job's `stage_variance`): wraps the
per-sweep recorder, gives each sweep row its schedule `entry` (1-based) and whether the mixer was on, and at the end of
each chi stage (a run of equal entries of `chi`) writes a stage row: the stop reason ("E_tol": the energy changed by at
most `tol` in the last two sweeps without the mixer; "max_sweeps"; "budget"), the changes between its sweeps without the
mixer, and with `variance` the kept state's <H> (constant included) and <H^2> - <H>^2 (`inner(H, psi, H, psi)`). With
`tol` > 0 the run calls `dmrg` once per stage and a settled stage ends its call (`checkdone!` returns true)."""
mutable struct StageRecorder <: AbstractObserver
    inner::SweepRecorder
    H::Any                              # the MPO on the run's device
    variance::Bool
    tol::Float64                        # stage_E_tol (0: off)
    mix::Vector{Bool}                   # mixer on, per schedule entry
    stage_of::Vector{Int}               # stage (1-based) of each entry
    bounds::Vector{UnitRange{Int}}      # entries of each stage
    offset::Int                         # schedule entries before the current dmrg call
    cur::Vector{Dict{String,Any}}       # sweep rows of the current stage
    stages::Vector{Dict{String,Any}}
    tol_met::Bool
end
StageRecorder(inner, H, variance, tol, mix, stage_of, bounds) =
    StageRecorder(inner, H, variance, tol, mix, stage_of, bounds, 0, Dict{String,Any}[], Dict{String,Any}[], false)

"Entries of each chi stage (maximal runs of equal consecutive entries) of a schedule's chi list."
function stage_ranges(chis::Vector{Int})
    out, a = UnitRange{Int}[], 1
    for k in 2:length(chis)+1
        if k > length(chis) || chis[k] != chis[a]
            push!(out, a:k-1)
            a = k
        end
    end
    return out
end

ITensorMPS.measure!(o::StageRecorder; kwargs...) = ITensorMPS.measure!(o.inner; kwargs...)

function ITensorMPS.checkdone!(o::StageRecorder; kwargs...)
    entry = o.offset + Int(kwargs[:sweep])
    kw = Dict{Symbol,Any}(kwargs)
    kw[:sweep] = entry                  # the budget's prediction reads the next entry's chi
    budget_stop = ITensorMPS.checkdone!(o.inner; kw...)
    row = o.inner.rows[end]
    row["sweep"] = length(o.inner.rows)
    row["entry"] = entry
    if o.inner.ent && !isempty(o.inner.ent_rows)
        o.inner.ent_rows[end]["sweep"] = row["sweep"]
        o.inner.ent_rows[end]["entry"] = entry
    end
    row["mixer"] = o.mix[entry]
    push!(o.cur, row)
    s = o.stage_of[entry]
    clean = Float64[r["energy"] for r in o.cur if !r["mixer"]]
    o.tol_met = o.tol > 0 && length(clean) >= 3 && abs(clean[end] - clean[end-1]) <= o.tol &&
                abs(clean[end-1] - clean[end-2]) <= o.tol
    if o.tol_met || budget_stop || entry == last(o.bounds[s])
        stop = o.tol_met ? "E_tol" : (entry == last(o.bounds[s]) ? "max_sweeps" : "budget")
        r = o.bounds[s]
        st = Dict{String,Any}("stage" => s - 1, "chi" => o.inner.chis[first(r)], "first_entry" => first(r),
                              "max_sweeps" => length(r), "n_sweeps" => length(o.cur), "stop" => stop,
                              "dE" => [clean[i] - clean[i-1] for i in 2:length(clean)], "E_sweep" => o.cur[end]["energy"])
        if o.variance
            t = time()
            psi = kwargs[:psi]
            nrm = real(inner(psi, psi))
            e = real(inner(psi', o.H, psi)) / nrm
            e2 = real(inner(o.H, psi, o.H, psi)) / nrm
            DEVICE[].sync()
            st["E"] = e + o.inner.constant
            st["variance"] = e2 - e^2
            st["norm"] = nrm
            st["var_wall_s"] = time() - t
            o.inner.t0 = time()         # the measurement does not count as the next sweep's time
        end
        push!(o.stages, st)
        empty!(o.cur)
        return o.tol_met || budget_stop
    end
    return budget_stop
end

# ---- verbs ----------------------------------------------------------------------------------------------------------

getopt(d, k, default) = (v = get(d, k, nothing); v === nothing ? default : v)

function set_threads!(job)
    n = getopt(job, "threads", nothing)
    n === nothing && (n = parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", "1")))
    BLAS.set_num_threads(Int(n))
    safe(() -> ITensors.NDTensors.Strided.disable_threads(), nothing)     # BLAS threads only
    return Int(n)
end

function initial_state(spec::Spec, sites, schedule, T; conserve_sz::Bool)
    init = getopt(schedule, "init", "neel")
    seed = Int(getopt(schedule, "seed", 0))
    Random.seed!(seed)
    if init isa AbstractVector
        return MPS(T, sites, state_names(spec, init))
    elseif init == "random"
        if conserve_sz
            # a random MPS of the S^z sector of the product state init_sz (ITensorMPS applies random two-site gates
            # that conserve the charge to it)
            sz = getopt(schedule, "init_sz", nothing)
            sz === nothing && throw(Unsupported("itensors: init 'random' with U1:Sz needs init_sz, S^z values of a product state of the sector"))
            return random_mps(T, sites, state_names(spec, sz); linkdims = min(16, Int(schedule["chi"][1])))
        end
        return random_mps(T, sites; linkdims = min(16, Int(schedule["chi"][1])))
    end
    throw(Unsupported("itensors: init must be 'random' or a list of S^z values (the Python backend maps 'neel'), not $init"))
end

"""Ground state (or the lowest state of the S^z sector of the initial product state) by two-site DMRG.
Job keys: spec (path), symmetry ("U1:Sz" | "none"), sector, schedule (the suite's Schedule as a dict, with init a
list of S^z values or "random"), threads, save_psi (optional HDF5 path), keep (keep the state for later verbs)."""
function ground_state(job)
    if getopt(job, "clear_states", true)
        empty!(STATES)
        DEVICE[].name == "gpu" && GC.gc(true)
    end
    t_setup = time()
    spec = read_spec(job["spec"])
    sch = job["schedule"]
    sym = getopt(job, "symmetry", "none")
    sym in ("U1:Sz", "none") || throw(Unsupported("itensors: symmetry $sym (U1:Sz or none; SU2 runs on block2)"))
    u1 = sym == "U1:Sz"
    u1 && !conserves_sz(spec) && error("itensors: U1:Sz requested but a term changes S^z")
    raw = getopt(sch, "raw_options", nothing)
    sites = make_sites(spec; conserve_sz = u1)
    T = isreal_spec(spec) ? Float64 : ComplexF64
    H = build_hamiltonian(spec, sites)
    psi0 = initial_state(spec, sites, sch, T; conserve_sz = u1)
    Hd, psid = todevice(H), todevice(psi0)
    chis = Int.(sch["chi"])
    n = length(chis)
    nmix = Int(getopt(sch, "mixer_sweeps", 0))
    mixer = Float64(getopt(sch, "mixer", 0.0))
    cutoff = Float64(getopt(sch, "cutoff", 1e-12))
    budget = getopt(sch, "stop_after_s", nothing)
    stage_tol = Float64(getopt(sch, "stage_E_tol", 0.0))
    stage_mix = Int(getopt(sch, "stage_mixer_sweeps", 0))
    want_var = Bool(getopt(job, "stage_variance", false))
    staged = stage_tol > 0 || stage_mix > 0 || want_var
    if staged && raw !== nothing && any(k -> String(k) in ("nsweeps", "maxdim", "mindim", "cutoff", "noise"), keys(raw))
        throw(Unsupported("itensors: chi-stage options and stage_variance with raw_options that set the sweeps (nsweeps, maxdim, mindim, cutoff, noise)"))
    end
    bounds = stage_ranges(chis)
    mixv, stage_of = fill(false, n), fill(0, n)
    for (si, r) in enumerate(bounds), k in r
        mixv[k] = k <= nmix || k - first(r) < stage_mix
        stage_of[k] = si
    end
    kw = Dict{Symbol,Any}(:nsweeps => n, :maxdim => chis, :mindim => 1, :cutoff => fill(cutoff^2, n),
                          :noise => [mixv[k] ? mixer : 0.0 for k in 1:n],
                          :eigsolve_tol => Float64(getopt(sch, "solver_tol", 1e-10)),
                          :eigsolve_krylovdim => 3, :eigsolve_maxiter => 1, :outputlevel => 0)
    if raw !== nothing     # backend-native options, verbatim (recorded by the caller)
        for (k, v) in raw
            kw[Symbol(k)] = v isa AbstractVector ? (all(x -> x isa Integer, v) ? Int.(v) : Float64.(v)) : v
        end
    end
    ent = getopt(job, "entanglement", nothing)
    obs = SweepRecorder(real(spec.constant), chis, budget === nothing ? Inf : Float64(budget);
                        ent = ent !== nothing && Bool(getopt(ent, "per_sweep", false)))
    DEVICE[].sync()
    setup_s = time() - t_setup
    t0 = time()
    obs.t0 = t0
    obs.t_start = t0
    sobs = nothing
    if !staged
        _, psi = dmrg(Hd, psid; observer = obs, kw...)
    else
        sobs = StageRecorder(obs, Hd, want_var, stage_tol, mixv, stage_of, bounds)
        if stage_tol > 0        # one dmrg call per stage, so that a settled stage can end
            psi = psid
            for r in bounds
                sobs.offset = first(r) - 1
                kws = copy(kw)
                kws[:nsweeps] = length(r)
                kws[:maxdim] = chis[r]
                kws[:cutoff] = kw[:cutoff][r]
                kws[:noise] = kw[:noise][r]
                obs.t0 = time()
                _, psi = dmrg(Hd, psi; observer = sobs, kws...)
                obs.stopped && break
            end
        else
            _, psi = dmrg(Hd, psid; observer = sobs, kw...)
        end
    end
    E = real(inner(psi', Hd, psi)) / real(inner(psi, psi)) + real(spec.constant)
    DEVICE[].sync()
    wall = time() - t0
    res = Dict{String,Any}("energy" => E, "sweeps" => obs.rows, "stopped_early" => obs.stopped,
                           "chi_final" => maxlinkdim(psi), "mpo_bond_dim" => maxlinkdim(H), "eltype" => string(T),
                           "qns" => u1, "wall_s" => wall, "setup_s" => setup_s, "storage" => storage_kind(psi),
                           "peak_device_mem_bytes" => obs.peak_mem, "peak_state_env_bytes" => obs.peak_held,
                           "maxrss_bytes" => Int(Sys.maxrss()),
                           "dmrg_options" => Dict(string(k) => v for (k, v) in kw), "model_hash" => spec.hash,
                           "device" => DEVICE[].name)
    sobs === nothing || (res["stages"] = sobs.stages)
    sp = getopt(job, "save_psi", nothing)
    sp === nothing || save_mps(sp, tocpu(psi); E = E, model_hash = spec.hash)
    xp = getopt(job, "export_psi", nothing)
    xp === nothing || write_export(xp, tocpu(psi), spec.S; E = E, model_hash = spec.hash)
    if ent !== nothing
        res["entanglement"] = entanglement_record(psi, spec.S, Int.(getopt(ent, "spectrum_bonds", [spec.N ÷ 2])); u1)
        obs.ent && (res["entanglement"]["sweeps"] = obs.ent_rows)
    end
    if getopt(job, "keep", true)
        res["state"] = keep_state!((; psi, H = Hd, spec, sites, sector = getopt(job, "sector", 0), symmetry = sym))
    end
    obsnames = getopt(job, "measure", String[])
    isempty(obsnames) || (res["observables"] = measure_state(psi, Hd, E - real(spec.constant), obsnames))
    return res
end

"""Observables of an MPS on its device: Sz (vector), SzSz (matrix, row i = site i), variance (<H^2> - <H>^2, without
the constant; `E` is <H> without the constant)."""
function measure_state(psi, H, E, names)
    out = Dict{String,Any}()
    pc = nothing
    for nm in names
        if nm in ("Sz", "SzSz")
            pc === nothing && (pc = tocpu(psi))
            if nm == "Sz"
                out["Sz"] = real.(expect(pc, "Sz"))
            else
                C = real.(correlation_matrix(pc, "Sz", "Sz"))
                out["SzSz"] = [C[i, :] for i in 1:size(C, 1)]
            end
        elseif nm == "variance"
            out["variance"] = real(inner(H, psi, H, psi)) / real(inner(psi, psi)) - E^2
        else
            throw(Unsupported("itensors: observable $nm (Sz, SzSz, variance)"))
        end
    end
    return out
end

function measure(job)
    id = Int(job["state"])
    haskey(STATES, id) || error("state $id is no longer kept (only the latest $(MAX_STATES[]); measure right after ground_state)")
    st = STATES[id]
    E = "variance" in job["observables"] ? real(inner(st.psi', st.H, st.psi)) / real(inner(st.psi, st.psi)) : 0.0
    return Dict{String,Any}("observables" => measure_state(st.psi, st.H, E, job["observables"]))
end

"<psi|H|psi>/<psi|psi> + constant for an MPS read from an ITensors HDF5 file (group `group`), on the spec's
Hamiltonian built on the state's own site indices (tags `retag` => the suite's site type first, e.g. Qubit => S=1/2).
With `state` (an id from ground_state) instead of `file`: the kept state, e.g. under a spec holding the terms of a
bulk region only (`dmrg_suite.finite_cyl.region_spec`)."
function energy_of_state(job)
    spec = read_spec(job["spec"])
    if getopt(job, "state", nothing) !== nothing
        psid = kept(job).psi
        length(psid) == spec.N || error("the state has $(length(psid)) sites, the spec $(spec.N)")
        H = build_hamiltonian(spec, siteinds(psid))
        Hd = todevice(H)
        psi = psid
    else
    psi = HDF5.h5open(job["file"], "r") do f
        HDF5.read(f, getopt(job, "group", "psi"), MPS)
    end
    length(psi) == spec.N || error("the state has $(length(psi)) sites, the spec $(spec.N)")
    rt = getopt(job, "retag", nothing)
    if rt !== nothing
        psi = replace_siteinds(psi, [replacetags(s, String(rt[1]), String(rt[2])) for s in siteinds(psi)])
    end
    sites = siteinds(psi)
    H = build_hamiltonian(spec, sites)
    Hd, psid = todevice(H), todevice(psi)
    end
    t0 = time()
    E = real(inner(psid', Hd, psid)) / real(inner(psid, psid)) + real(spec.constant)
    DEVICE[].sync()
    return Dict{String,Any}("energy" => E, "chi" => maxlinkdim(psi), "eltype" => string(eltype(psi[1])),
                            "mpo_bond_dim" => maxlinkdim(H), "wall_s" => time() - t0, "model_hash" => spec.hash,
                            "storage" => storage_kind(psid))
end

# ---- entanglement, products of site operators, state export (finite_cyl) -------------------------------------------

"von Neumann (-sum p ln p) and Renyi-2 (-ln sum p^2) entropies of the weights p (zeros dropped, normalized here)."
function entropies_of(p::AbstractVector{<:Real})
    q = [x for x in p if x > 0]
    isempty(q) && return 0.0, 0.0
    q ./= sum(q)
    vn = 0.0
    for x in q
        vn -= x * log(x)
    end
    return vn, -log(sum(abs2, q))
end

"Position ranges of the blocks of an index (one range for an index without quantum numbers)."
function block_ranges(i::Index)
    hasqns(i) || return [1:dim(i)]
    out = UnitRange{Int}[]
    o = 0
    for n in 1:ITensors.nblocks(i)
        d = ITensors.blockdim(i, n)
        push!(out, (o + 1):(o + d))
        o += d
    end
    return out
end

"2 S^z of each block of a site index (local state p has S^z = S - (p - 1); blocks in position order)."
site_block_charges(s::Index, S) = [round(Int, 2S) - 2 * (first(r) - 1) for r in block_ranges(s)]

"Per-position charges of index i from its per-block charges qb."
expand_charges(i::Index, qb) = reduce(vcat, [fill(q, length(r)) for (q, r) in zip(qb, block_ranges(i))])

"""2 S^z of each block of index `out` of a U(1) tensor T whose other indices have known charges (`known`: index =>
charge per block): the sum of the known charges over any nonzero block of T it appears in. This is the left-block
S^z whatever ITensors' arrow conventions and wherever the MPS keeps its flux; all appearances must agree."""
function block_charges(T::ITensor, known::Vector, out::Index)
    is = collect(inds(T))
    kp = [(findfirst(==(first(k)), is), last(k)) for k in known]
    po = findfirst(==(out), is)
    (po === nothing || any(p === nothing for (p, _) in kp)) && error("block_charges: index not on the tensor")
    q = fill(typemin(Int), ITensors.nblocks(out))
    for blk in nzblocks(T)
        t = Int.(Tuple(blk))
        v = sum(qs[t[p]] for (p, qs) in kp)
        n = t[po]
        if q[n] == typemin(Int)
            q[n] = v
        elseif q[n] != v
            error("block_charges: block $n of index $out has charges $(q[n]) and $v (not a U(1) state)")
        end
    end
    any(==(typemin(Int)), q) && error("block_charges: a block of $out appears in no nonzero block")
    return q
end

"The diagonal of the singular-value tensor Sv (indices u, v), in the position order of u (one nonzero per row)."
function diag_values(Sv::ITensor, u::Index)
    v = only(filter(!=(u), collect(inds(Sv))))
    M = Array(tocpu(Sv), u, v)
    return [maximum(abs, view(M, k, :)) for k in 1:size(M, 1)]
end

"""Entanglement of a finite MPS at every bond b = 1 .. N-1, the cut after b sites (suite sites 0 .. b-1 on the left):
von Neumann and Renyi-2 entropies and the bond dimension, and at the bonds in `spectrum_bonds` the Schmidt values
(descending, normalized) with, for a U(1) state (`u1`), the 2 S^z of the left block of each. One left-to-right sweep
of exact SVDs (no truncation) on a copy of psi, on psi's device; psi itself is not changed."""
function entanglement_record(psi0::MPS, S::Float64, spectrum_bonds; u1::Bool)
    DEVICE[].sync()
    t0 = time()
    psi = orthogonalize!(copy(psi0), 1)
    N = length(psi)
    svn, sr2, chi = zeros(N - 1), zeros(N - 1), zeros(Int, N - 1)
    want = Set(Int.(spectrum_bonds))
    spectra = Dict{String,Any}()
    ql = Int[]                       # charge per block of the link left of site b
    for b in 1:(N - 1)
        s = siteind(psi, b)
        l = b > 1 ? linkind(psi, b - 1) : nothing
        A = psi[b]
        U, Sv, V = l === nothing ? svd(A, s) : svd(A, l, s)
        u = commonind(U, Sv)
        sv = diag_values(Sv, u)
        p = sv .^ 2
        svn[b], sr2[b] = entropies_of(p)
        chi[b] = dim(u)
        qu = Int[]
        if u1
            known = l === nothing ? Any[s => site_block_charges(s, S)] : Any[l => ql, s => site_block_charges(s, S)]
            qu = block_charges(U, known, u)
        end
        if b in want
            o = sortperm(sv; rev = true)
            rec = Dict{String,Any}("schmidt" => sv[o] ./ sqrt(sum(p)))
            u1 && (rec["charge_2Sz"] = expand_charges(u, qu)[o])
            spectra[string(b)] = rec
        end
        psi[b] = U
        psi[b + 1] = (Sv * V) * psi[b + 1]
        ql = qu
    end
    DEVICE[].sync()
    return Dict{String,Any}("bonds" => collect(1:(N - 1)), "S_vn" => svn, "S_renyi2" => sr2, "chi" => chi,
                            "spectra" => spectra, "charges" => u1, "wall_s" => time() - t0,
                            "convention" => "bond b = the cut after b sites (suite sites 0..b-1 on the left); " *
                                            "charge_2Sz = 2 S^z of the left block")
end

"The kept state of a job (key state) or, with key file, the MPS in that ITensors HDF5 file (group `group`)."
function kept(job)
    id = Int(job["state"])
    haskey(STATES, id) || error("state $id is no longer kept (only the latest $(MAX_STATES[]))")
    return STATES[id]
end

function job_mps(job)
    getopt(job, "state", nothing) !== nothing && return kept(job).psi
    psi = HDF5.h5open(job["file"], "r") do f
        HDF5.read(f, getopt(job, "group", "psi"), MPS)
    end
    return todevice(psi)
end

"S of the sites of an MPS, from the dimension of its first site index."
spin_of(psi::MPS) = (dim(siteind(psi, 1)) - 1) / 2

"Entanglement record (entanglement_record) of a kept state or a stored one. Job keys: state | file, spectrum_bonds."
function entanglement_verb(job)
    psi = job_mps(job)
    return entanglement_record(psi, spin_of(psi), Int.(getopt(job, "spectrum_bonds", [length(psi) ÷ 2]));
                               u1 = hasqns(siteind(psi, 1)))
end

const ITOP = Dict("Sz" => "Sz", "Sx" => "Sx", "Sy" => "Sy", "Sp" => "S+", "Sm" => "S-")
const DSZ = Dict("Sp" => 1, "Sm" => -1)

"""<psi| prod_k op_k |psi> / <psi|psi> for single-site operators, one per site (sites 1-based): the contraction runs
over sites a .. b only, with psi's orthogonality centre moved to a (psi's gauge changes, not its state)."""
function product_expect!(psi::MPS, ops::Vector{Tuple{String,Int}})
    d = Dict(s => o for (o, s) in ops)
    length(d) == length(ops) || error("product_expect: one operator per site")
    a, b = extrema(keys(d))
    orthogonalize!(psi, a)
    sites = siteinds(psi)
    L = nothing
    for j in a:b
        A = psi[j]
        K = haskey(d, j) ? noprime(todevice(op(ITOP[d[j]], sites[j])) * A) : A
        pr = Index[]
        j > a && push!(pr, linkind(psi, j - 1))
        j < b && push!(pr, linkind(psi, j))
        Bra = dag(isempty(pr) ? A : prime(A, pr...))
        L = L === nothing ? K * Bra : L * K * Bra
    end
    return scalar(L) / norm(psi)^2
end

"""Expectation values of products of site operators: job keys state | file, products = [[c, [[op, site], ...]], ...]
(op in Sz, Sx, Sy, Sp, Sm; sites 0-based, one op per site). A product that changes S^z is 0 on a U(1) state."""
function expect_products(job)
    psi = job_mps(job)
    u1 = hasqns(siteind(psi, 1))
    vals = ComplexF64[]
    DEVICE[].sync()
    t0 = time()
    for pr in job["products"]
        c = parse_coef(pr[1])
        ops = [(String(f[1]), Int(f[2]) + 1) for f in pr[2]]
        if u1 && sum(get(DSZ, o, 0) for (o, _) in ops) != 0
            push!(vals, 0.0im)
            continue
        end
        push!(vals, c * product_expect!(psi, ops))
    end
    DEVICE[].sync()
    return Dict{String,Any}("re" => real.(vals), "im" => imag.(vals), "wall_s" => time() - t0)
end

"""Write a finite MPS in the suite's plain format `dmrg_suite.mps/1` (read by `dmrg_suite.finite_cyl.load_mps`): per
site k (0-based) a dataset Bk, the tensor as a dense array (left link, site, right link) (a dimension-1 link at the
ends), the site index in the suite's order (position p: S^z = S - (p - 1)), deflate-compressed so that block-sparse
zeros cost little; attributes schema, N, S, qns (1: U(1) block structure; the reader recovers the charges from the
nonzero pattern), eltype, energy, model_hash."""
function write_export(path, psi::MPS, S; E = NaN, model_hash = "")
    N = length(psi)
    N >= 2 || error("export: at least two sites")
    tmp = path * ".tmp$(getpid())"
    HDF5.h5open(tmp, "w") do f
        string_attribute!(f, "schema", "dmrg_suite.mps/1")
        HDF5.attributes(f)["N"] = N
        HDF5.attributes(f)["S"] = Float64(S)
        HDF5.attributes(f)["qns"] = Int(hasqns(siteind(psi, 1)))
        HDF5.attributes(f)["energy"] = Float64(E)
        string_attribute!(f, "eltype", string(eltype(psi[1])))
        string_attribute!(f, "model_hash", model_hash)
        for k in 1:N
            s = siteind(psi, k)
            A = if k == 1
                r = linkind(psi, 1)
                reshape(Array(psi[k], s, r), 1, dim(s), dim(r))
            elseif k == N
                l = linkind(psi, N - 1)
                reshape(Array(psi[k], l, s), dim(l), dim(s), 1)
            else
                Array(psi[k], linkind(psi, k - 1), s, linkind(psi, k))
            end
            f["B$(k - 1)", chunk = size(A), deflate = 3] = A
        end
    end
    mv(tmp, path; force = true)
    return path
end

"Export a kept or stored MPS (job keys state | file, out) in the format of write_export."
function export_mps(job)
    psi = tocpu(job_mps(job))
    write_export(job["out"], psi, spin_of(psi); E = Float64(getopt(job, "energy", NaN)),
                 model_hash = String(getopt(job, "model_hash", "")))
    return Dict{String,Any}("out" => job["out"], "N" => length(psi), "chi" => maxlinkdim(psi), "qns" => hasqns(siteind(psi, 1)))
end

function tocomplex(psi::MPS)
    return MPS([complex(t) for t in psi.data], psi.llim, psi.rlim)
end

"""Real-time evolution |psi(t)> = exp(-i H t)|psi(0)> by TDVP (ITensorMPS), recording observables at `times`, with H
the job's spec. Job keys: spec, state (an id from ground_state: a quench when its spec differs) or init (S^z values of
a product state), symmetry, times (ascending,
from 0), dt (the step; each interval is split into round(interval/dt) equal steps), chi, cutoff (on singular values),
nsite (2 grows the bond dimension; 1 keeps it), observables (Sz, SzSz), solver (exponentiate options)."""
function evolve(job)
    t_setup = time()
    if haskey(job, "state") && job["state"] !== nothing
        id = Int(job["state"])
        haskey(STATES, id) || error("state $id is no longer kept")
        st = STATES[id]
        psi = st.psi
        # the evolution's H is the job's spec (a quench when it differs from the state's), on the state's own sites
        spec = read_spec(job["spec"])
        spec.N == length(psi) || error("the spec has $(spec.N) sites, the state $(length(psi))")
        hasqns(siteinds(psi)[1]) && !conserves_sz(spec) && error("the state conserves S^z, the spec does not")
        Hd = spec.hash == st.spec.hash ? st.H : todevice(build_hamiltonian(spec, siteinds(tocpu(psi))))
    else
        spec = read_spec(job["spec"])
        sym = getopt(job, "symmetry", "none")
        u1 = sym == "U1:Sz"
        u1 && !conserves_sz(spec) && error("itensors: U1:Sz requested but a term changes S^z")
        sites = make_sites(spec; conserve_sz = u1)
        Hd = todevice(build_hamiltonian(spec, sites))
        psi = todevice(MPS(ComplexF64, sites, state_names(spec, job["init"])))
    end
    psi = tocomplex(psi)
    times = Float64.(job["times"])
    dt = Float64(job["dt"])
    chi = Int(job["chi"])
    cutoff = Float64(getopt(job, "cutoff", 1e-12))^2
    nsite = Int(getopt(job, "nsite", 2))
    solver = getopt(job, "solver", Dict{String,Any}())
    ukw = (; tol = Float64(getopt(solver, "tol", 1e-12)), krylovdim = Int(getopt(solver, "krylovdim", 30)),
           maxiter = Int(getopt(solver, "maxiter", 100)), eager = true)
    names = getopt(job, "observables", ["Sz"])
    rec = Dict{String,Any}("t" => Float64[], "chi" => Int[], "norm" => Float64[], "wall_s" => Float64[],
                           "device_mem_bytes" => Int[])
    for nm in names
        rec[nm] = Any[]
    end
    tcur = 0.0
    DEVICE[].sync()
    setup_s = time() - t_setup
    tstart = time()
    function record!(t)
        o = measure_state(psi, Hd, 0.0, names)
        push!(rec["t"], t), push!(rec["chi"], maxlinkdim(psi)), push!(rec["norm"], real(norm(psi)))
        push!(rec["wall_s"], time() - tstart), push!(rec["device_mem_bytes"], DEVICE[].mem_used())
        for nm in names
            push!(rec[nm], o[nm])
        end
    end
    for t in times
        t < tcur - 1e-12 && error("times must ascend from 0")
        if t > tcur + 1e-12
            nsteps = max(1, round(Int, (t - tcur) / dt))
            psi = tdvp(Hd, -im * (t - tcur), psi; nsteps = nsteps, nsite = nsite, maxdim = chi, cutoff = cutoff,
                       normalize = false, outputlevel = 0, updater_kwargs = ukw)
            DEVICE[].sync()
            tcur = t
        end
        record!(t)
    end
    rec["setup_s"] = setup_s
    rec["wall_s_total"] = time() - tstart
    rec["storage"] = storage_kind(psi)
    rec["model_hash"] = spec.hash
    rec["device"] = DEVICE[].name
    rec["nsite"] = nsite
    rec["maxrss_bytes"] = Int(Sys.maxrss())
    return rec
end

"""<bra| O_i |ket> for every site i and every operator name in `ops` (an (length(ops), n) complex matrix), by left and
right environments of the two states (on the states' device; scalars come back to the CPU)."""
function site_overlaps(bra::MPS, ket::MPS, sites, ops)
    n = length(ket)
    b = sim(linkinds, dag(bra))
    Ls = Vector{ITensor}(undef, n)
    Ls[1] = ket[1] * b[1]
    for i in 2:n
        Ls[i] = (Ls[i-1] * ket[i]) * b[i]
    end
    Rs = Vector{ITensor}(undef, n)
    Rs[n] = ket[n] * b[n]
    for i in n-1:-1:1
        Rs[i] = (Rs[i+1] * ket[i]) * b[i]
    end
    out = zeros(ComplexF64, length(ops), n)
    for i in 1:n, (a, o) in enumerate(ops)
        x = noprime(todevice(op(o, sites[i])) * ket[i])
        i > 1 && (x = Ls[i-1] * x)
        x = x * b[i]
        i < n && (x = x * Rs[i+1])
        out[a, i] = scalar(tocpu(x))
    end
    return out
end

"""Kick correlator after a quench (a kick applied to a quench start):
G_m[a, i](t) = <psi(t)| O^a_i |phi_m(t)>, psi(0) = the start state, phi_m(0) = B_m psi(0) with B_m the operator of
kick m at its site, both evolved by the same TDVP steps under the job's spec (a quench when the start is not its
eigenstate; for an eigenstate this is the ground-state correlator with its phase). Job keys: spec; the start as
state (an id from ground_state) or file (+ group, retag, as energy_of_state; e.g. an MPS on Qubit sites); kicks
[[site (0-based chain position), op name], ...]; ops (default Sx, Sy, Sz: spin operators, Pauli = 2 S); times
(ascending from 0), dt (each interval split into round(interval / dt) equal steps), chi, cutoff (on singular values),
nsite (2: two-site TDVP, bonds grow to chi; 1: one-site), gse (> 0: global Krylov subspace expansion of that many
vectors before every step, ITensorMPS.expand, with gse_cutoff), solver (exponentiate options), out (a JSONL file: one
line per record, written as it goes, so a run stopped by its time limit keeps what it reached). Start states with
quantum numbers are refused (an S^x kick or measurement leaves the charge sector)."""
function kick_quench(job)
    t_setup = time()
    spec = read_spec(job["spec"])
    if haskey(job, "state") && job["state"] !== nothing
        id = Int(job["state"])
        haskey(STATES, id) || error("state $id is no longer kept")
        psi0 = tocpu(STATES[id].psi)
    else
        psi0 = HDF5.h5open(String(job["file"]), "r") do f
            HDF5.read(f, getopt(job, "group", "psi"), MPS)
        end
        rt = getopt(job, "retag", nothing)
        if rt !== nothing
            psi0 = replace_siteinds(psi0, [replacetags(s, String(rt[1]), String(rt[2])) for s in siteinds(psi0)])
        end
    end
    length(psi0) == spec.N || error("the spec has $(spec.N) sites, the start state $(length(psi0))")
    hasqns(siteinds(psi0)[1]) && throw(Unsupported("kick_quench: the start state conserves quantum numbers; use symmetry none"))
    psi0 = tocomplex(psi0)
    sites = siteinds(psi0)
    Hd = todevice(build_hamiltonian(spec, sites))
    kicks = [(Int(k[1]) + 1, String(k[2])) for k in job["kicks"]]
    ops = String.(getopt(job, "ops", ["Sx", "Sy", "Sz"]))
    psi = todevice(psi0)
    phis = MPS[]
    for (j, o) in kicks
        phi = copy(psi0)
        phi[j] = noprime(op(o, sites[j]) * phi[j])
        push!(phis, todevice(phi))
    end
    times = Float64.(job["times"])
    dt = Float64(job["dt"])
    chi = Int(job["chi"])
    cutoff = Float64(getopt(job, "cutoff", 1e-12))^2
    nsite = Int(getopt(job, "nsite", 2))
    gse = Int(getopt(job, "gse", 0))
    gse_cut = Float64(getopt(job, "gse_cutoff", 1e-8))
    solver = getopt(job, "solver", Dict{String,Any}())
    ukw = (; tol = Float64(getopt(solver, "tol", 1e-12)), krylovdim = Int(getopt(solver, "krylovdim", 30)),
           maxiter = Int(getopt(solver, "maxiter", 100)), eager = true)
    out = getopt(job, "out", nothing)
    c0 = real(spec.constant)
    Eq = real(inner(psi', Hd, psi)) / real(inner(psi, psi)) + c0          # the start's energy under the quench H
    rec = Dict{String,Any}("t" => Float64[], "G_re" => Any[], "G_im" => Any[], "chi_psi" => Int[], "chi_phi" => Any[],
                           "norm_psi" => Float64[], "norm_phi" => Any[], "E_psi" => Float64[], "wall_s" => Float64[],
                           "device_mem_bytes" => Int[])
    DEVICE[].sync()
    setup_s = time() - t_setup
    tstart = time()
    function advance(phi, h, nsteps)
        if gse <= 0
            return tdvp(Hd, -im * h * nsteps, phi; nsteps = nsteps, nsite = nsite, maxdim = chi, cutoff = cutoff,
                        normalize = false, outputlevel = 0, updater_kwargs = ukw)
        end
        for _ in 1:nsteps
            phi = ITensorMPS.expand(phi, Hd; alg = "global_krylov", krylovdim = gse, cutoff = gse_cut)
            phi = tdvp(Hd, -im * h, phi; nsteps = 1, nsite = nsite, maxdim = chi, cutoff = cutoff, normalize = false,
                       outputlevel = 0, updater_kwargs = ukw)
        end
        return phi
    end
    function record!(t)
        G = [site_overlaps(psi, phi, sites, ops) for phi in phis]
        push!(rec["t"], t)
        push!(rec["G_re"], [[real.(g[a, :]) for a in 1:length(ops)] for g in G])
        push!(rec["G_im"], [[imag.(g[a, :]) for a in 1:length(ops)] for g in G])
        push!(rec["chi_psi"], maxlinkdim(psi)), push!(rec["chi_phi"], [maxlinkdim(p) for p in phis])
        push!(rec["norm_psi"], real(norm(psi))), push!(rec["norm_phi"], [real(norm(p)) for p in phis])
        push!(rec["E_psi"], real(inner(psi', Hd, psi)) / real(inner(psi, psi)) + c0)
        push!(rec["wall_s"], time() - tstart), push!(rec["device_mem_bytes"], DEVICE[].mem_used())
        if out !== nothing
            open(String(out), "a") do io
                JSON3.write(io, Dict(k => (v isa AbstractVector ? last(v) : v) for (k, v) in rec))
                println(io)
            end
        end
    end
    tcur = 0.0
    for t in times
        t < tcur - 1e-12 && error("times must ascend from 0")
        if t > tcur + 1e-12
            nsteps = max(1, round(Int, (t - tcur) / dt))
            h = (t - tcur) / nsteps
            psi = advance(psi, h, nsteps)
            for m in eachindex(phis)
                phis[m] = advance(phis[m], h, nsteps)
            end
            DEVICE[].sync()
            tcur = t
        end
        record!(t)
    end
    rec["E_quench"] = Eq
    rec["setup_s"] = setup_s
    rec["wall_s_total"] = time() - tstart
    rec["storage"] = storage_kind(psi)
    rec["model_hash"] = spec.hash
    rec["device"] = DEVICE[].name
    rec["nsite"] = nsite
    rec["gse"] = gse
    rec["kicks"] = [[j - 1, o] for (j, o) in kicks]
    rec["ops"] = ops
    rec["maxrss_bytes"] = Int(Sys.maxrss())
    return rec
end

function dense(job)
    spec = read_spec(job["spec"])
    M = dense_hamiltonian(spec)
    return Dict{String,Any}("re" => [real.(M[i, :]) for i in 1:size(M, 1)],
                            "im" => [imag.(M[i, :]) for i in 1:size(M, 1)], "nterms" => length(spec.terms),
                            "constant" => [real(spec.constant), imag(spec.constant)], "model_hash" => spec.hash)
end

# ---- provenance and files ------------------------------------------------------------------------------------------

function manifest_sha256()
    p = joinpath(dirname(Base.active_project()), "Manifest.toml")
    return isfile(p) ? bytes2hex(SHA.sha256(read(p))) : "none"
end

function versions()
    v = Dict{String,Any}("julia" => string(VERSION), "ITensors" => string(pkgversion(ITensors)),
                         "ITensorMPS" => string(pkgversion(ITensorMPS)),
                         "NDTensors" => string(pkgversion(ITensors.NDTensors)), "HDF5" => string(pkgversion(HDF5)),
                         "manifest_sha256" => manifest_sha256(), "project" => Base.active_project(),
                         "blas" => string(BLAS.get_config()), "blas_threads" => BLAS.get_num_threads(),
                         "julia_threads" => Threads.nthreads())
    return v
end

backend_version() = "ITensors $(pkgversion(ITensors)) / ITensorMPS $(pkgversion(ITensorMPS)) / NDTensors " *
                    "$(pkgversion(ITensors.NDTensors)) (" * DEVICE[].name * ")"

info_verb(job) = Dict{String,Any}("versions" => versions(), "device" => DEVICE[].info(), "backend_version" => backend_version(),
                             "host" => gethostname(), "pid" => getpid())

"(commit, dirty) of the suite: git in a checkout, _build_info.json in a frozen source tree."
function suite_commit()
    if isdir(joinpath(REPO, ".git")) || isfile(joinpath(REPO, ".git"))
        try
            sha = strip(read(`git -C $REPO rev-parse HEAD`, String))
            dirty = !isempty(strip(read(`git -C $REPO status --porcelain --untracked-files=no`, String)))
            return String(sha), dirty
        catch
        end
    end
    bi = joinpath(SUITE, "_build_info.json")
    if isfile(bi)
        d = JSON3.read(read(bi, String), Dict{String,Any})
        return String(d["commit"]), Bool(get(d, "dirty", false))
    end
    return "unknown", true
end

"The suite's version: `__version__` in the Python package's `__init__.py` (\"unknown\" if it cannot be read)."
function suite_version()
    try
        m = match(r"^__version__\s*=\s*[\"']([^\"']+)[\"']"m, read(joinpath(SUITE, "__init__.py"), String))
        return m === nothing ? "unknown" : String(m.captures[1])
    catch
        return "unknown"
    end
end

"A scalar variable-length UTF-8 string attribute (h5py reads it as str; HDF5.jl's default fixed-length is bytes)."
function string_attribute!(obj, name::AbstractString, s::AbstractString)
    dt = HDF5.datatype(String)
    a = HDF5.create_attribute(obj, name, dt, HDF5.dataspace(s))
    HDF5.write_attribute(a, dt, s)
    close(a)
    close(dt)
end

function save_mps(path, psi::MPS; E = NaN, model_hash = "")
    tmp = path * ".tmp$(getpid())"
    HDF5.h5open(tmp, "w") do f
        HDF5.write(f, "psi", psi)
        HDF5.attributes(f)["energy"] = E
        string_attribute!(f, "model_hash", model_hash)
    end
    mv(tmp, path; force = true)
    return path
end

"""Provenance record of a standalone run (the keys of the Python `provenance.REQUIRED_KEYS`; the Python-only ones
say so), plus julia, the Manifest hash and the device."""
function provenance(job, spec::Spec, started)
    sha, dirty = suite_commit()
    sch = getopt(job, "schedule", Dict{String,Any}())
    return Dict{String,Any}("suite_commit" => sha, "suite_commit_short" => first(sha, 7),
                            "suite_version" => suite_version(), "dirty" => dirty,
                            "allow_dirty" => Bool(getopt(job, "allow_dirty", false)),
                            "backend" => DEVICE[].name == "gpu" ? "itensors-gpu" : "itensors",
                            "backend_version" => backend_version(), "python" => "n/a (julia driver)",
                            "numpy" => "n/a (julia driver)", "blas" => string(BLAS.get_config()),
                            "threads" => Dict("blas" => BLAS.get_num_threads(), "julia" => Threads.nthreads()),
                            "pip_lock_sha256" => "n/a (julia driver)", "manifest_sha256" => manifest_sha256(),
                            "julia" => string(VERSION), "host" => gethostname(),
                            "slurm_job" => get(ENV, "SLURM_JOB_ID", nothing), "argv" => vcat(PROGRAM_FILE, ARGS),
                            "config" => job, "model_hash" => spec.hash, "model_name" => spec.name,
                            "schedule" => sch, "seed" => getopt(sch, "seed", 0), "device" => DEVICE[].info(),
                            "started" => started, "finished" => nothing)
end

now_iso() = Dates.format(Dates.now(), "yyyy-mm-ddTHH:MM:SS")

"""The suite's result file (schema dmrg_suite.result/1, as dmrg_suite.provenance.write_result): root attributes
schema, energy, symmetry, sector, provenance (JSON), model (the spec JSON); group sweeps (one dataset per record key);
group observables; plus a JSON sidecar <name>.json. Both written atomically."""
function write_result_h5(path, res, spec::Spec, prov; symmetry = "none", sector = 0)
    mkpath(dirname(abspath(path)))
    tmp = path * ".tmp$(getpid())"
    HDF5.h5open(tmp, "w") do f
        string_attribute!(f, "schema", RESULT_SCHEMA)
        HDF5.attributes(f)["energy"] = Float64(res["energy"])
        string_attribute!(f, "symmetry", symmetry)
        HDF5.attributes(f)["sector"] = Int64(sector)
        string_attribute!(f, "provenance", JSON3.write(prov))
        string_attribute!(f, "model", spec.json)
        g = HDF5.create_group(f, "sweeps")
        rows = res["sweeps"]
        for k in keys(rows[1])
            g[k] = [r[k] for r in rows]
        end
        o = HDF5.create_group(f, "observables")
        for (k, v) in get(res, "observables", Dict{String,Any}())
            o[k] = v isa AbstractVector && !isempty(v) && first(v) isa AbstractVector ? permutedims(reduce(hcat, v)) : v
        end
        ent = get(res, "entanglement", nothing)
        ent === nothing || write_entanglement!(f, ent)
    end
    mv(tmp, path; force = true)
    side = replace(path, r"\.h5$" => "") * ".json"
    tmpj = side * ".tmp$(getpid())"
    open(tmpj, "w") do io
        JSON3.write(io, Dict("schema" => RESULT_SCHEMA, "energy" => res["energy"], "symmetry" => symmetry,
                             "sector" => sector, "provenance" => prov, "sweeps" => res["sweeps"],
                             "extra" => Dict(k => v for (k, v) in res if !(k in ("sweeps", "observables")))))
    end
    mv(tmpj, side; force = true)
    return path
end

"""Group `entanglement` of the result file (the layout of dmrg_suite.provenance.write_result): datasets bonds, S_vn,
S_renyi2, chi; spectra/<bond>/{schmidt, charge_2Sz}; with per-sweep records also sweep and S_vn_sweeps,
S_renyi2_sweeps (h5py shape: sweep x bond)."""
function write_entanglement!(f, ent)
    g = HDF5.create_group(f, "entanglement")
    for k in ("bonds", "S_vn", "S_renyi2", "chi")
        g[k] = collect(ent[k])
    end
    sp = HDF5.create_group(g, "spectra")
    for (b, r) in ent["spectra"]
        h = HDF5.create_group(sp, string(b))
        h["schmidt"] = collect(Float64, r["schmidt"])
        haskey(r, "charge_2Sz") && (h["charge_2Sz"] = collect(Int, r["charge_2Sz"]))
    end
    rows = get(ent, "sweeps", nothing)
    if rows !== nothing && !isempty(rows)
        g["sweep"] = [Int(r["sweep"]) for r in rows]
        g["S_vn_sweeps"] = reduce(hcat, [collect(Float64, r["S_vn"]) for r in rows])
        g["S_renyi2_sweeps"] = reduce(hcat, [collect(Float64, r["S_renyi2"]) for r in rows])
    end
    return g
end

"""One standalone ground-state run (the driver's `run` mode): refuses a dirty suite tree unless allow_dirty, runs
`ground_state`, writes `out` (HDF5 + sidecar). The job's init may be "neel" here (alternating +S/-S, then raised to
the sector, as dmrg_suite.backends.neel)."""
function run_standalone(job)
    started = now_iso()
    spec = read_spec(job["spec"])
    prov = provenance(job, spec, started)
    if prov["dirty"] && !prov["allow_dirty"]
        error("dmrg_suite tree at $REPO is dirty; commit, or pass allow_dirty (recorded)")
    end
    sch = job["schedule"]
    if getopt(sch, "init", "neel") == "neel"
        sch["init"] = neel(spec, Int(getopt(job, "sector", 0)))
    elseif sch["init"] == "random" && getopt(job, "symmetry", "none") == "U1:Sz" && getopt(sch, "init_sz", nothing) === nothing
        sch["init_sz"] = neel(spec, Int(getopt(job, "sector", 0)))     # a random state of the sector
    end
    res = ground_state(job)
    prov["finished"] = now_iso()
    write_result_h5(job["out"], res, spec, prov; symmetry = getopt(job, "symmetry", "none"),
                    sector = getopt(job, "sector", 0))
    return res
end

"Product state of S^z values: alternating +S, -S, then raised or lowered site by site to reach 2 S^z = twoSz."
function neel(spec::Spec, twoSz::Int)
    S = spec.S
    sz = [isodd(i) ? -S : S for i in 0:spec.N-1]
    tot = round(Int, 2 * sum(sz))
    i = 1
    while tot < twoSz
        if sz[i] < S
            sz[i] += 1
            tot += 2
        else
            i += 1
        end
    end
    while tot > twoSz
        if sz[i] > -S
            sz[i] -= 1
            tot -= 2
        else
            i += 1
        end
    end
    return sz
end

function free(job)
    delete!(STATES, Int(job["state"]))
    return Dict{String,Any}("freed" => job["state"])
end

include(joinpath(@__DIR__, "idmrg.jl"))      # verb idmrg: iDMRG of an infinite MPS (dmrg_suite.infinite_gpu)

const VERBS = Dict("info" => info_verb, "ground_state" => ground_state, "measure" => measure, "evolve" => evolve,
                   "kick_quench" => kick_quench, "dense" => dense, "energy_of_state" => energy_of_state, "free" => free, "run" => run_standalone,
                   "entanglement" => entanglement_verb, "expect_products" => expect_products, "export_mps" => export_mps,
                   "idmrg" => idmrg)

"Run one job (a Dict with key verb) and return its result Dict."
function run_job(job::AbstractDict)
    set_threads!(job)
    verb = String(job["verb"])
    haskey(VERBS, verb) || error("unknown verb $verb; have $(sort(collect(keys(VERBS))))")
    return VERBS[verb](job)
end

end # module
