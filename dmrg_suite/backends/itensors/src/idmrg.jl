# iDMRG of an infinite MPS on the device (verb `idmrg`); included by DMRGSuiteJL.jl.
#
# What it is. Two-site iDMRG with TeNPy's sweep schedule, environments and energy estimate (TeNPy 1.1
# `TwoSiteDMRGEngine` on an infinite MPS), written on ITensors so that it runs on a GPU. The Hamiltonian is not built
# here: the Python side (dmrg_suite.infinite_gpu) writes TeNPy's own infinite MPO of the spec (the W tensors of one
# unit cell, with their U(1) charges) and the start iMPS into one HDF5 file, and reads the result back into a TeNPy
# MPS. So H is exactly the matrix product operator the TeNPy route uses, and the state is a TeNPy iMPS for every
# measurement of the suite (anyons, infinite).
#
# State. One tensor per site of the unit cell with a form, :A (left-orthonormal) or :B (right-orthonormal), and the
# Schmidt values of every bond (a vector, in the position order of the bond index): TeNPy's representation. Forms are
# converted with the Schmidt values (B = Λ_L^-1 A Λ_R, pseudo-inverse below `pinv_tol`), only where TeNPy's
# schedule needs it (the start guesses of two updates per sweep).
#
# Indices (sites i = 1 .. L, bond i = the bond left of site i, bond L + 1 = bond 1):
#   s[i]   site index;  M[i] = (lb[i], s[i], dag(lb[i+1]));  W[i] = (wl[i], s[i]', dag(s[i]), dag(wl[i+1]))
#   LP[i]  everything left of site i:  (dag(lb[i]), dag(wl[i]), lb[i]')
#   RP[i]  everything right of site i: (lb[i+1], wl[i+1], dag(lb[i+1])')
# A TeNPy leg with qconj +1 is an ITensors index with direction Out, -1 In, with the same charges (2 S^z), so the
# block structure and data are TeNPy's.
#
# Sweep (TeNPy get_sweep_schedule, two sites, infinite): updates at bonds (i, i+1) for i = 1 .. L (right), then
# i = L+1, L, .. 2 (left; L+1 is bond (1, 2) of the next unit cell), with TeNPy's choice of which environments each
# update renews. The energy per site is TeNPy's estimate: the change of the eigenvalue of the two-site problem (the
# total energy of the system the environments describe) between an update and the one 2L updates before, divided by
# the growth of that system in sites.
#
# Mixer: White's density-matrix perturbation, as TeNPy's DensityMatrixMixer: the reduced density matrix of the side
# whose environment the update renews gets amplitude x sum_w X_w X_w^+ (X = the left (right) part of H applied to the
# two-site state, w the MPO bond index without its two identity components), the kept basis are its eigenvectors, and
# the projected state is then split by an exact SVD (so the bond stays diagonal).
#
# Start. From a product state the environments start at the MPO's identities on the boundary bond (`boundary_envs!`)
# and grow one unit cell per sweep without optimization (start_env sweeps, TeNPy's default 1). A warm start (a
# converged iMPS) needs environments as deep as its correlations reach: one cell deep, the first updates optimize the
# state for a short open segment and move it far from itself, even at its own chi with the mixer off. So, as TeNPy
# does for every infinite run, a warm start begins from the environments' fixed point under the transfer matrix,
# computed by TeNPy (`MPOEnvironment`) on the Python side and carried by the problem file (group `env`), then runs its
# start_env sweeps. A resumed run takes its checkpoint's environments.

const KRYLOV = parentmodule(ITensorMPS.eigsolve)   # KrylovKit (a dependency of ITensorMPS, not of this project)
const QNAME = "Sz"

struct Leg
    charges::Vector{Int}
    dims::Vector{Int}
    qconj::Int
end

# ---- files: TeNPy npc arrays as blocks --------------------------------------------------------------------------------

function read_leg(g, k)
    dims = Int.(vec(read(g["leg$(k)_dims"])))
    ch = haskey(g, "leg$(k)_charges") ? Int.(vec(read(g["leg$(k)_charges"]))) : Int[]
    return Leg(ch, dims, Int(HDF5.read_attribute(g, "leg$(k)_qconj")))
end

function make_index(l::Leg, qn::Bool; tags = "")
    qn || return Index(sum(l.dims); tags)
    return Index([QN(QNAME, c) => d for (c, d) in zip(l.charges, l.dims)]; dir = l.qconj > 0 ? ITensors.Out : ITensors.In,
                 tags)
end

"Does leg `l` describe index `i` (blocks, charges, direction)?"
function leg_matches(l::Leg, i::Index, qn::Bool)
    qn || return sum(l.dims) == dim(i)
    nb = ITensors.nblocks(i)
    nb == length(l.dims) || return false
    for n in 1:nb
        ITensors.blockdim(i, n) == l.dims[n] || return false
        ITensors.val(ITensors.qn(i, n), QNAME) == l.charges[n] || return false
    end
    return (ITensors.dir(i) == ITensors.Out) == (l.qconj > 0)
end

function check_leg(g, k, i::Index, qn::Bool, what)
    l = read_leg(g, k)
    leg_matches(l, i, qn) || error("idmrg: leg $k of $what does not match its neighbour (charges, sizes or direction)")
end

"An ITensor with indices `inds` (in this order) from the blocks of a group written by dmrg_suite.infinite_gpu."
function read_block_tensor(g, inds::Vector, qn::Bool, ::Type{T}) where {T}
    re = Float64.(vec(read(g["data_re"])))
    data = haskey(g, "data_im") ? complex.(re, Float64.(vec(read(g["data_im"])))) : re
    data = T <: Real ? T.(real.(data)) : T.(data)
    if !qn
        return ITensor(reshape(data, Tuple(dim.(inds))), inds...)
    end
    blk = Int.(read(g["blocks"]))        # h5py (nnz, rank) in C order = (rank, nnz) here; 1-based block numbers
    off = Int.(vec(read(g["offsets"])))
    nnz = length(off) - 1
    blocks = [ITensors.NDTensors.Block(Tuple(blk[:, n])) for n in 1:nnz]
    t = ITensors.NDTensors.BlockSparseTensor(T, blocks, Tuple(inds))
    for n in 1:nnz
        v = ITensors.NDTensors.blockview(t, blocks[n])
        copyto!(v, reshape(view(data, (off[n] + 1):off[n + 1]), size(v)))
    end
    return ITensors.itensor(t)
end

function write_leg!(g, k, i::Index)
    if hasqns(i)
        nb = ITensors.nblocks(i)
        g["leg$(k)_dims"] = [ITensors.blockdim(i, n) for n in 1:nb]
        g["leg$(k)_charges"] = [ITensors.val(ITensors.qn(i, n), QNAME) for n in 1:nb]
        HDF5.attributes(g)["leg$(k)_qconj"] = ITensors.dir(i) == ITensors.Out ? 1 : -1
    else
        g["leg$(k)_dims"] = [dim(i)]
        HDF5.attributes(g)["leg$(k)_qconj"] = 1
    end
end

"Write X with its indices in the order `order` as blocks (the format read_block_tensor reads)."
function write_block_tensor!(g, X::ITensor, order::Vector)
    X = tocpu(permute(X, order...))
    for (k, i) in enumerate(order)
        write_leg!(g, k - 1, i)
    end
    cplx = eltype(X) <: Complex
    if !hasqns(X)
        A = Array(X, order...)
        g["data_re"] = vec(real.(A))
        cplx && (g["data_im"] = vec(imag.(A)))
        return g
    end
    t = ITensors.tensor(X)
    blks = collect(ITensors.NDTensors.nzblocks(t))
    r = length(order)
    B = zeros(Int, r, length(blks))
    parts = Vector{Vector{eltype(X)}}(undef, length(blks))
    for (n, b) in enumerate(blks)
        B[:, n] = [Int(b[k]) for k in 1:r]
        parts[n] = vec(Array(ITensors.NDTensors.blockview(t, b)))
    end
    off = cumsum(vcat(0, length.(parts)))
    data = isempty(parts) ? eltype(X)[] : reduce(vcat, parts)
    g["blocks"] = B
    g["offsets"] = off
    g["data_re"] = real.(data)
    cplx && (g["data_im"] = imag.(data))
    return g
end

# ---- bond vectors -------------------------------------------------------------------------------------------------

"Position of index `i` among the indices of `T` (by id and prime level; the direction does not matter)."
function index_pos(T::ITensor, i::Index)
    p = findfirst(x -> ITensors.id(x) == ITensors.id(i) && plev(x) == plev(i), collect(inds(T)))
    p === nothing && error("idmrg: index $(ITensors.id(i)) $(tags(i)) plev $(plev(i)) not on the tensor, which has " *
                           join(["$(ITensors.id(x)) $(tags(x)) plev $(plev(x))" for x in inds(T)], "; "))
    return p
end

devvec(v::AbstractVector) = DEVICE[].name == "cpu" ? v : DEVICE[].array_type(v)

"""Multiply T in place along index `i` by `vals` (one per position of i, in position order). The broadcast runs on
the raw arrays (`NDTensors.array`: the tensor's own memory, reshaped; a CuArray on the GPU): a broadcast between an
NDTensors block (DenseTensor) and a CuArray falls back to scalar indexing, which CUDA.jl refuses (every U(1)
run on the GPU stopped here before this helper)."""
function scale_index!(T::ITensor, i::Index, vals::AbstractVector{<:Real})
    p = index_pos(T, i)
    t = ITensors.tensor(T)
    vd = devvec(collect(Float64, vals))
    if !hasqns(T)
        A = ITensors.NDTensors.array(t)
        A .*= reshape(vd, ntuple(k -> k == p ? length(vals) : 1, ndims(A)))
        return T
    end
    rng = block_ranges(inds(T)[p])
    for blk in ITensors.NDTensors.nzblocks(t)
        v = ITensors.NDTensors.array(ITensors.NDTensors.blockview(t, blk))
        r = rng[Int(blk[p])]
        v .*= reshape(vd[r], ntuple(k -> k == p ? length(r) : 1, ndims(v)))
    end
    return T
end

scaled(T::ITensor, i::Index, vals) = scale_index!(copy(T), i, vals)

pinv_vals(v, tol) = [x > tol ? 1 / x : 0.0 for x in v]

"The diagonal of a (block-)diagonal S from svd, in the position order of its index `i`."
function diag_values_by(S::ITensor, i::Index)
    Sc = tocpu(S)
    st = ITensors.storage(Sc)
    d = Array(ITensors.NDTensors.data(st))
    hasqns(Sc) || return Float64.(abs.(d))
    p = index_pos(Sc, i)
    out = zeros(Float64, dim(i))
    rng = block_ranges(inds(Sc)[p])
    for (blk, off) in pairs(ITensors.NDTensors.blockoffsets(st))
        r = rng[Int(blk[p])]
        out[r] .= abs.(d[(off + 1):(off + length(r))])
    end
    return out
end

"S with every diagonal entry set to 1: maps the svd's right index onto its left one."
function ones_like(S::ITensor)
    S1 = copy(S)
    fill!(ITensors.NDTensors.data(ITensors.storage(S1)), one(eltype(S1)))
    return S1
end

# ---- the engine -------------------------------------------------------------------------------------------------------

mutable struct IState
    L::Int
    T::DataType
    qn::Bool
    s::Vector{Index}
    wl::Vector{Index}
    W::Vector{ITensor}
    lb::Vector{Index}
    M::Vector{ITensor}
    form::Vector{Symbol}
    lam::Vector{Vector{Float64}}
    LP::Vector{Any}
    RP::Vector{Any}
    ageL::Vector{Int}
    ageR::Vector{Int}
    IdL::Vector{Int}
    IdR::Vector{Int}
    maskL::Vector{Any}
    maskR::Vector{Any}
    Es::Vector{Float64}
    ages::Vector{Int}
    offload::Bool          # environments kept in host memory between uses (job option offload_envs)
    work::Vector{Int}      # this sweep's largest tensor (stored bytes) made by the eigensolver's H x [1] and the mixer [2]
end

site(st::IState, i) = mod1(i, st.L)

"""An environment as it is kept between uses: in host memory with `offload_envs` (only the two an update reads are on
the device then: at chi 4096 the cell's environments alone are about the size of the GPU), else where it was made."""
stash(st::IState, t) = st.offload ? tocpu(t) : t

"An environment on the device for use (a no-op when it is there already, and on the CPU)."
ondevice(t) = todevice(t)

"Two-site state on bond (i, i+1) from the stored forms (TeNPy get_theta); an inverse only for a B followed by an A."
function theta(st::IState, i, tol)
    a, b, c = site(st, i), site(st, i + 1), site(st, i + 2)
    Ma, Mb = st.M[a], st.M[b]
    if st.form[b] == :A
        Bb = scaled(Mb, dag(st.lb[c]), st.lam[c])
        st.form[a] == :A && return Ma * Bb
        scale_index!(Bb, st.lb[b], pinv_vals(st.lam[b], tol))
        return scaled(Ma, st.lb[a], st.lam[a]) * Bb
    end
    Th = st.form[a] == :A ? scaled(Ma, dag(st.lb[b]), st.lam[b]) : scaled(Ma, st.lb[a], st.lam[a])
    return Th * Mb
end

"Site i as a right-orthonormal tensor B."
function bform(st::IState, i, tol)
    st.form[i] == :B && return st.M[i]
    j = site(st, i + 1)
    B = scaled(st.M[i], st.lb[i], pinv_vals(st.lam[i], tol))
    return scale_index!(B, dag(st.lb[j]), st.lam[j])
end

function grow_left!(st::IState, a, b, A, LPa = ondevice(st.LP[a]))
    st.LP[b] = stash(st, LPa * A * st.W[a] * dag(prime(A)))
    st.ageL[b] = st.ageL[a] + 1
end

function grow_right!(st::IState, a, b, B, RPb = ondevice(st.RP[b]))
    st.RP[a] = stash(st, RPb * B * st.W[b] * dag(prime(B)))
    st.ageR[a] = st.ageR[b] + 1
end

"Projector on MPO bond b without its identity components (the mixer's weights), for the left (right) noise term."
function mixer_mask(st::IState, b, left::Bool)
    cache = left ? st.maskL : st.maskR
    cache[b] === nothing || return cache[b]
    w = left ? st.wl[b] : dag(st.wl[b])
    ws = sim(w)
    P = ITensor(Float64, w, dag(ws))
    for p in 1:dim(w)
        (p == st.IdL[b] || p == st.IdR[b]) && continue
        P[w => p, dag(ws) => p] = 1.0
    end
    cache[b] = todevice(P)
    return cache[b]
end

"""TeNPy's truncate (tenpy.linalg.truncation.truncate), ported: which of the Schmidt values S to keep (position
order). The constraints chi_max, degeneracy_tol (cut only where log S jumps by >= tol), svd_min (keep S >= svd_min)
and trunc_cut apply in TeNPy's order, and one that would leave no allowed cut is dropped (TeNPy warns); the smallest
allowed cut wins (keep as many as allowed)."""
function tenpy_keep(S::AbstractVector{<:Real}, chi, svd_min, deg_tol, trunc_cut)
    n = length(S)
    n == 0 && return Bool[]
    logS = [x <= 0 ? log(1e-100) : log(x) for x in S]
    piv = sortperm(logS)
    ls = logS[piv]
    good = trues(n)
    comb(g2) = (r = good .& g2; any(r) ? r : good)
    if chi !== nothing
        g2 = falses(n)
        g2[max(1, n - chi + 1):n] .= true
        good = comb(g2)
    end
    if deg_tol !== nothing && deg_tol > 0
        g2 = trues(n)
        for k in 2:n
            g2[k] = ls[k] - ls[k - 1] >= deg_tol
        end
        good = comb(g2)
    end
    svd_min === nothing || (good = comb(ls .>= log(svd_min)))
    if trunc_cut !== nothing
        good = comb(cumsum(Float64.(S[piv]) .^ 2) .> trunc_cut^2)
    end
    cut = findfirst(good)
    keep = falses(n)
    keep[piv[cut:end]] .= true
    return keep
end

"""Projector (dag(u), unew) onto the kept positions of u, and unew (same blocks as u, only the kept positions, in
order; blocks with nothing kept are dropped)."""
function keep_projector(u::Index, keep::AbstractVector{Bool})
    if !hasqns(u)
        k = count(keep)
        unew = Index(k; tags = tags(u))
        P = zeros(Float64, dim(u), k)
        j = 0
        for p in 1:dim(u)
            keep[p] || continue
            j += 1
            P[p, j] = 1.0
        end
        return ITensor(P, dag(u), unew), unew
    end
    rng = block_ranges(u)
    kept = [findall(view(keep, r)) for r in rng]
    bs = [b for b in eachindex(rng) if !isempty(kept[b])]
    unew = Index([ITensors.qn(u, b) => length(kept[b]) for b in bs]; dir = ITensors.dir(u), tags = tags(u))
    blocks = [ITensors.NDTensors.Block(b, k) for (k, b) in enumerate(bs)]
    t = ITensors.NDTensors.BlockSparseTensor(Float64, blocks, (dag(u), unew))
    for (k, b) in enumerate(bs)
        v = ITensors.NDTensors.blockview(t, blocks[k])
        fill!(v, 0.0)
        for (j, p) in enumerate(kept[b])
            v[p, j] = 1.0
        end
    end
    return ITensors.itensor(t), unew
end

"""Eigenbasis of the (perturbed, trace 1) reduced density matrix of θ on `Is` (as ITensors' factorize_eigen), kept
by TeNPy's rule on the square roots of its eigenvalues (TeNPy's DensityMatrixMixer). Returns the isometry (Is, u)."""
function eig_basis(θ, Is, nt, amp, o)
    simIs = sim(Is)
    ρ = θ * replaceinds(dag(θ), Is, simIs)
    tr = 1.0
    if nt !== nothing
        drho = amp * (nt * dag(noprime(nt)))
        ρ = ρ + noprime(replaceinds(drho, Is, dag(simIs)))
        tr += amp * norm(nt)^2
    end
    F = eigen(ρ / tr, Is, simIs; ishermitian = true)
    U = F.Vt
    u = only(filter(x -> !any(y -> ITensors.id(y) == ITensors.id(x), Is), collect(inds(U))))
    w = max.(diag_values_signed(F.D), 0.0)
    w ./= sum(w)
    keep = tenpy_keep(sqrt.(w), o.chi, o.cutoff, o.deg_tol, o.trunc_cut)
    all(keep) && return U
    P, _ = keep_projector(u, keep)
    return U * todevice(P)
end

"The diagonal of a (block-)diagonal tensor in the position order of its first index, signs kept."
function diag_values_signed(D::ITensor)
    Dc = tocpu(D)
    st = ITensors.storage(Dc)
    d = Array(ITensors.NDTensors.data(st))
    hasqns(Dc) || return Float64.(real.(d))
    i = inds(Dc)[1]
    out = zeros(Float64, dim(i))
    rng = block_ranges(i)
    for (blk, off) in pairs(ITensors.NDTensors.blockoffsets(st))
        r = rng[Int(blk[1])]
        out[r] .= real.(d[(off + 1):(off + length(r))])
    end
    return out
end

"""The mixer's term X on bond (a, b) (module notes): LP θ W_a P for the left side, RP θ W_b P for the right one, P the
mask of MPO bond (a, b) without its identity components (mixer_mask). Contracted environment first, with P folded into
W, so that no intermediate holds both MPO bonds of a site and none is larger than the eigensolver's own H x
intermediates. The right side was θ W_b RP P before 2026-12-16: θ W_b first holds chi^2 d^2 w^2 numbers, a 23.9 GiB
allocation at width 6, chi 2048 (9.4 GiB at width 4, chi 1536), which stopped those runs on a 40 GB
GPU. The largest intermediate goes into st.work[2] (the sweep's mixer_peak_bytes)."""
function mixer_term(st::IState, θ, a, b, left::Bool, LPa, RPb)
    X = left ? LPa * θ : RPb * θ
    WP = left ? st.W[a] * mixer_mask(st, b, true) : st.W[b] * mixer_mask(st, b, false)
    nt = X * WP
    st.work[2] = max(st.work[2], stored_bytes(X), stored_bytes(nt))
    return nt
end

"""Split θ on bond (a, b): (A, B, Schmidt values, discarded weight, new bond index as on site b). Without the mixer:
an SVD, truncated by TeNPy's rule (tenpy_keep: chi, svd_min = cutoff, degeneracy_tol, trunc_cut). With it: the kept
eigenbases of the perturbed density matrices of the sides whose environments the update renews, then an exact SVD of
θ projected on them (so the bond stays diagonal). `LPa`, `RPb`: the environments on the device (read by the mixer)."""
function split_theta(st::IState, θ, a, b, c, mixL::Bool, mixR::Bool, o, LPa, RPb)
    Lis = (st.lb[a], st.s[a])
    Ris = (st.s[b], dag(st.lb[c]))
    tg = (; lefttags = "Link,l=$b", righttags = "Link,r=$b")
    if o.amp <= 0 || !(mixL || mixR)
        U, S, V = svd(θ, Lis...; tg...)
        x = commonind(U, S)
        lall = diag_values_by(S, commonind(S, U))
        keep = tenpy_keep(lall, o.chi, o.cutoff, o.deg_tol, o.trunc_cut)
        B = ones_like(S) * V
        if all(keep)
            A, lam, nb = U, lall, dag(x)
        else
            P, unew = keep_projector(x, keep)
            P = todevice(P)
            A, B, lam, nb = U * P, B * dag(P), lall[keep], dag(unew)
        end
        nrm = norm(lam)
        return A, B, lam ./ nrm, max(0.0, 1 - nrm^2 / sum(abs2, lall)), nb
    end
    U = mixL ? eig_basis(θ, Lis, mixer_term(st, θ, a, b, true, LPa, RPb), o.amp, o) : nothing
    V = mixR ? eig_basis(θ, Ris, mixer_term(st, θ, a, b, false, LPa, RPb), o.amp, o) : nothing
    if U !== nothing && V !== nothing
        C = dag(U) * θ * dag(V)
        X, S, Y = svd(C, commonind(C, U); tg...)
        A, B = U * X, ones_like(S) * (Y * V)
    elseif U !== nothing
        C = dag(U) * θ
        X, S, Y = svd(C, commonind(C, U); tg...)
        A, B = U * X, ones_like(S) * Y
    else
        C = θ * dag(V)
        X, S, Y = svd(C, Lis...; tg...)
        A, B = X, ones_like(S) * (Y * V)
    end
    lam = diag_values_by(S, commonind(S, A))
    nrm = norm(lam)
    return A, B, lam ./ nrm, max(0.0, 1 - nrm^2), dag(commonind(A, S))
end

entropy_vn(lam) = (p = [x^2 for x in lam if x > 0]; -sum(x * log(x) for x in p))

"""One update of bond (i, i+1): optimize (Lanczos from the stored state) or only re-split, then renew the
environments TeNPy's schedule asks for. Returns (E0, age, discarded weight, matvecs, eigensolver converged).
Lanczos as TeNPy's: at most krylovdim (TeNPy's N_max, 20) vectors; it stops early once the residual is below
eig_tol. KrylovKit's warning when it does not (every update of the width-6 BFG cell at chi 512: TeNPy's Lanczos also
takes all 20 steps there) is off; the count goes into the sweep's record (n_eig_unconverged)."""
function update!(st::IState, i, uLP::Bool, uRP::Bool, optimize::Bool, o)
    a, b, c = site(st, i), site(st, i + 1), site(st, i + 2)
    θ = theta(st, i, o.pinv_tol)
    E0, nmv, conv = NaN, 0, true
    age = st.ageL[a] + 2 + st.ageR[b]
    LPa = optimize || uLP ? ondevice(st.LP[a]) : nothing
    RPb = optimize || uRP ? ondevice(st.RP[b]) : nothing
    if optimize
        Wa, Wb = st.W[a], st.W[b]
        H = x -> begin          # ((((LP x) W_a) W_b) RP), as LPa * x * Wa * Wb * RPb; the largest step into st.work[1]
            t1 = LPa * x
            t2 = t1 * Wa
            t3 = t2 * Wb
            st.work[1] = max(st.work[1], stored_bytes(t1), stored_bytes(t2), stored_bytes(t3))
            noprime(t3 * RPb)
        end
        vals, vecs, info = KRYLOV.eigsolve(H, θ, 1, :SR; ishermitian = true, tol = o.eig_tol, krylovdim = o.krylovdim,
                                           maxiter = o.maxiter, eager = true, verbosity = 0)
        E0, θ, nmv, conv = real(vals[1]), vecs[1], info.numops, info.converged >= 1
    else
        θ = θ / norm(θ)
    end
    A, B, lam, err, nb = split_theta(st, θ, a, b, c, uLP, uRP, o, LPa, RPb)
    st.M[a], st.form[a] = A, :A
    st.M[b], st.form[b] = B, :B
    st.lb[b], st.lam[b] = nb, lam
    uLP && grow_left!(st, a, b, A, LPa)
    uRP && grow_right!(st, a, b, B, RPb)
    return E0, age, err, nmv, conv
end

"The update list of one sweep: (i, update LP, update RP) (TeNPy, two sites, infinite)."
function schedule_of(L)
    right = [(i, true, i <= 2) for i in 1:L]
    left = [(i, i >= L, true) for i in (L + 1):-1:2]
    return right, left
end

"Free environments that the rest of the sweep does not read before it rewrites them (module notes)."
function free_after!(st::IState, i, right::Bool)
    L = st.L
    if right
        j = i + 1                       # RP[j] was read; rewritten by the left pass before its next read
        3 <= j <= L && (st.RP[j] = nothing)
    else
        3 <= i <= L && (st.LP[i] = nothing)
    end
end

function sweep!(st::IState, optimize::Bool, o; stats = nothing)
    right, left = schedule_of(st.L)
    maxerr, nmv, nup, nbad = 0.0, 0, 0, 0
    for (k, (i, uL, uR)) in enumerate(right)
        E0, age, err, n, conv = update!(st, i, uL, uR, optimize, o)
        free_after!(st, i, true)
        maxerr, nmv, nup, nbad = max(maxerr, err), nmv + n, nup + 1, nbad + !conv
        optimize && (push!(st.Es, E0); push!(st.ages, age))
        stats === nothing || stats(i, true)
    end
    for (i, uL, uR) in left
        E0, age, err, n, conv = update!(st, i, uL, uR, optimize, o)
        free_after!(st, i, false)
        maxerr, nmv, nup, nbad = max(maxerr, err), nmv + n, nup + 1, nbad + !conv
        optimize && (push!(st.Es, E0); push!(st.ages, age))
        stats === nothing || stats(i, false)
    end
    return maxerr, nmv / max(nup, 1), nbad
end

"TeNPy's energy per site: the last update against the one 2L updates before."
function energy_estimate(st::IState)
    n = length(st.Es)
    n < 2 && return NaN
    d = min(1 + 2 * st.L, n)
    g = st.ages[end] - st.ages[end - d + 1]
    return g == 0 ? NaN : (st.Es[end] - st.Es[end - d + 1]) / g
end

"TeNPy's norm_test: per site ||Λ_L B B^+ Λ_L - Λ_L^2|| and ||B^+ Λ_L^2 B - Λ_R^2||; returns the 2-norm over all."
function norm_err(st::IState, tol)
    tot = 0.0
    for i in 1:st.L
        j = site(st, i + 1)
        B = bform(st, i, tol)
        th = scaled(B, st.lb[i], st.lam[i])
        l, r = st.lb[i], dag(st.lb[j])
        ρL = th * dag(prime(th, l))
        IL = scale_index!(todevice(ITensors.denseblocks(delta(Float64, l, dag(prime(l))))), prime(l), st.lam[i] .^ 2)
        ρR = th * dag(prime(th, r))
        IR = scale_index!(todevice(ITensors.denseblocks(delta(Float64, r, dag(prime(r))))), prime(r), st.lam[j] .^ 2)
        tot += norm(ρL - IL)^2 + norm(ρR - IR)^2
    end
    return sqrt(tot)
end

function bond_entropies(st::IState)
    return [entropy_vn(st.lam[i]) for i in 1:st.L]
end

"Bytes held by the state, the MPO and the environments in memory now."
function held_bytes(st::IState)
    b = 0
    for t in vcat(st.M, st.W, [x for x in st.LP if x !== nothing], [x for x in st.RP if x !== nothing])
        x = stored_bytes(t)
        x < 0 && return -1
        b += x
    end
    return b
end

# ---- set-up, checkpoints, output ---------------------------------------------------------------------------------------

"Read the problem (MPO and start iMPS, or a checkpoint's iMPS): returns the IState with every site in B form."
function read_problem(path, ckpt)
    HDF5.h5open(path, "r") do f
        L = Int(HDF5.read_attribute(f, "L"))
        qn = Bool(HDF5.read_attribute(f, "qn"))
        src = ckpt === nothing ? f : HDF5.h5open(ckpt, "r")
        try
            cplx = Bool(HDF5.read_attribute(f, "complex")) || Bool(HDF5.read_attribute(src, "complex"))
            T = cplx ? ComplexF64 : Float64
            mpo, psi = f["mpo"], src["psi"]
            s = [make_index(read_leg(psi["B$(i - 1)"], 1), qn; tags = "Site,n=$i") for i in 1:L]
            lb = [make_index(read_leg(psi["B$(i - 1)"], 0), qn; tags = "Link,b=$i") for i in 1:L]
            wl = [make_index(read_leg(mpo["W$(i - 1)"], 0), qn; tags = "MPO,w=$i") for i in 1:L]
            W, M = ITensor[], ITensor[]
            for i in 1:L
                j = mod1(i + 1, L)
                g = mpo["W$(i - 1)"]
                check_leg(g, 1, dag(wl[j]), qn, "W$(i - 1)")
                check_leg(g, 2, prime(s[i]), qn, "W$(i - 1)")
                check_leg(g, 3, dag(s[i]), qn, "W$(i - 1)")
                push!(W, todevice(read_block_tensor(g, [wl[i], dag(wl[j]), prime(s[i]), dag(s[i])], qn, T)))
                h = psi["B$(i - 1)"]
                check_leg(h, 2, dag(lb[j]), qn, "B$(i - 1)")
                push!(M, todevice(read_block_tensor(h, [lb[i], s[i], dag(lb[j])], qn, T)))
            end
            lam = [Float64.(vec(read(psi["S$(i - 1)"]))) for i in 1:L]
            all(length(lam[i]) == dim(lb[i]) for i in 1:L) || error("idmrg: Schmidt values do not match the bonds")
            IdL = Int.(vec(read(mpo["IdL"])))      # per bond, 1-based position, 0 = none
            IdR = Int.(vec(read(mpo["IdR"])))
            st = IState(L, T, qn, s, wl, W, lb, M, fill(:B, L), lam, Any[nothing for _ in 1:L],
                        Any[nothing for _ in 1:L], zeros(Int, L), zeros(Int, L), IdL, IdR,
                        Any[nothing for _ in 1:L], Any[nothing for _ in 1:L], Float64[], Int[], false, zeros(Int, 2))
            return st, src
        catch
            ckpt === nothing || close(src)
            rethrow()
        end
    end
end

"Boundary environments: LP[1] = 1 on the left identity of the MPO, RP[L] on the right one (TeNPy's start)."
function boundary_envs!(st::IState)
    L, T = st.L, st.T
    l, w = st.lb[1], st.wl[1]
    st.LP[1] = stash(st, todevice(ITensors.denseblocks(delta(T, dag(l), prime(l))) * onehot(T, dag(w) => st.IdL[1])))
    st.RP[L] = stash(st, todevice(ITensors.denseblocks(delta(T, l, dag(prime(l)))) * onehot(T, w => st.IdR[1])))
    st.ageL[1] = 0
    st.ageR[L] = 0
end

"""LP[1] and RP[L] with their ages from an `env` group (a checkpoint's, or a warm start's problem file's, written by
`write_state!` or by dmrg_suite.infinite_gpu.write_problem); every leg is checked against this run's bond 1 and its
(bunched) MPO bond."""
function read_envs!(st::IState, e, what)
    l, w = st.lb[1], st.wl[1]
    iLP, iRP = [dag(l), dag(w), prime(l)], [l, w, dag(prime(l))]
    for k in 1:3
        check_leg(e["LP"], k - 1, iLP[k], st.qn, "$what LP")
        check_leg(e["RP"], k - 1, iRP[k], st.qn, "$what RP")
    end
    st.LP[1] = stash(st, todevice(read_block_tensor(e["LP"], iLP, st.qn, st.T)))
    st.RP[st.L] = stash(st, todevice(read_block_tensor(e["RP"], iRP, st.qn, st.T)))
    st.ageL[1] = Int(HDF5.read_attribute(e, "ageL"))
    st.ageR[st.L] = Int(HDF5.read_attribute(e, "ageR"))
end

"RP[i] for i = L-1 .. 1 from RP[L] and the state (B form)."
function build_right_envs!(st::IState, tol)
    for i in (st.L - 1):-1:1
        grow_right!(st, i, i + 1, bform(st, i + 1, tol))
    end
end

function write_state!(f, st::IState, tol; envs::Bool = false)
    HDF5.attributes(f)["L"] = st.L
    HDF5.attributes(f)["qn"] = Int(st.qn)
    HDF5.attributes(f)["complex"] = Int(st.T <: Complex)
    g = HDF5.create_group(f, "psi")
    for i in 1:st.L
        j = site(st, i + 1)
        h = HDF5.create_group(g, "B$(i - 1)")
        write_block_tensor!(h, bform(st, i, tol), [st.lb[i], st.s[i], dag(st.lb[j])])
        g["S$(i - 1)"] = st.lam[i]
    end
    if envs
        e = HDF5.create_group(f, "env")
        l, w = st.lb[1], st.wl[1]
        write_block_tensor!(HDF5.create_group(e, "LP"), st.LP[1], [dag(l), dag(w), prime(l)])
        write_block_tensor!(HDF5.create_group(e, "RP"), st.RP[st.L], [l, w, dag(prime(l))])
        HDF5.attributes(e)["ageL"] = st.ageL[1]
        HDF5.attributes(e)["ageR"] = st.ageR[st.L]
        e["Es"] = st.Es
        e["ages"] = st.ages
    end
end

function atomic_h5(f::Function, path)
    tmp = path * ".tmp$(getpid())"
    HDF5.h5open(f, tmp, "w")
    mv(tmp, path; force = true)
    return path
end

"""iDMRG of the problem file `problem` (verb idmrg). Job keys: problem, out, schedule {chi (one per sweep), mixer,
mixer_sweeps, cutoff, eig_tol, krylovdim, maxiter, E_tol, S_tol, check_every, min_sweeps, stop_after_s, start_env,
norm_tol, norm_tol_iter, pinv_tol, offload_envs}, energy_offset (per site, added to every energy reported), checkpoint (path),
checkpoint_every (sweeps), resume (bool: continue the checkpoint), log_tag."""
function idmrg(job)
    t_setup = time()
    sch = job["schedule"]
    chis = Int.(sch["chi"])
    n = length(chis)
    offset = Float64(getopt(job, "energy_offset", 0.0))
    cutoff = Float64(getopt(sch, "cutoff", 1e-12))
    pinv_tol = Float64(getopt(sch, "pinv_tol", max(cutoff, 1e-14)))
    ckpt = getopt(job, "checkpoint", nothing)
    resume = Bool(getopt(job, "resume", false)) && ckpt !== nothing && isfile(ckpt)
    tag = String(getopt(job, "log_tag", DEVICE[].name == "gpu" ? "itensors-gpu iDMRG" : "itensors iDMRG"))
    st, src = read_problem(job["problem"], resume ? ckpt : nothing)
    st.offload = Bool(getopt(sch, "offload_envs", false))
    st.L >= 3 || throw(Unsupported("idmrg: a unit cell of 3 or more sites (with 2 the two tensors of an update share both bonds)"))
    done_sweeps, rows = 0, Dict{String,Any}[]
    try
        if resume
            e = src["env"]
            read_envs!(st, e, "the checkpoint's")
            append!(st.Es, Float64.(vec(read(e["Es"]))))
            append!(st.ages, Int.(vec(read(e["ages"]))))
            rows = JSON3.read(HDF5.read_attribute(src, "rows"), Vector{Dict{String,Any}})
            done_sweeps = length(rows)
        else    # a warm start's problem file carries its fixed-point environments (module notes, "Start")
            warm = HDF5.h5open(job["problem"], "r") do f
                haskey(f, "env") && (read_envs!(st, f["env"], "the problem file's"); true)
            end
            warm || boundary_envs!(st)
        end
    finally
        resume && close(src)
    end
    build_right_envs!(st, pinv_tol)
    mix = Float64(getopt(sch, "mixer", 0.0))
    nmix = Int(getopt(sch, "mixer_sweeps", 0))
    deg_tol = getopt(sch, "degeneracy_tol", nothing)
    deg_tol === nothing || (deg_tol = Float64(deg_tol))
    trunc_cut = Float64(getopt(sch, "trunc_cut", 1e-14))
    opts(k; optimize = true) = (; chi = chis[min(k, n)], cutoff, pinv_tol, deg_tol, trunc_cut,
                                 amp = optimize && k <= nmix ? mix : 0.0,
                                 eig_tol = Float64(getopt(sch, "eig_tol", sqrt(Float64(getopt(sch, "solver_tol", 1e-10))))),
                                 krylovdim = Int(getopt(sch, "krylovdim", 20)), maxiter = Int(getopt(sch, "maxiter", 1)))
    DEVICE[].sync()
    setup_s = time() - t_setup
    t0 = time()
    peak_held, peak_pool = -1, -1
    probe = (i, right) -> (peak_pool = max(peak_pool, DEVICE[].pool_used());
                           i == st.L && (peak_held = max(peak_held, held_bytes(st))))
    if !resume
        for _ in 1:Int(getopt(sch, "start_env", 1))
            sweep!(st, false, opts(1; optimize = false); stats = probe)
        end
    end
    E_tol, S_tol = Float64(getopt(sch, "E_tol", 0.0)), Float64(getopt(sch, "S_tol", 0.0))
    converge = E_tol > 0 || S_tol > 0
    ce = max(1, Int(something(getopt(sch, "check_every", nothing), 1)))
    ramp_end = something(findlast(k -> chis[k] != chis[end], 1:n), 0) + 1
    min_sweeps = Int(getopt(sch, "min_sweeps", converge ? ramp_end : n))
    budget = getopt(sch, "stop_after_s", nothing)
    ck_every = Int(getopt(job, "checkpoint_every", 1))
    stopped, converged = false, false
    last_ck = done_sweeps
    function checkpoint!()
        ckpt === nothing && return
        atomic_h5(ckpt) do f
            write_state!(f, st, pinv_tol; envs = true)
            string_attribute!(f, "rows", JSON3.write(rows))
        end
        last_ck = length(rows)
    end
    k = done_sweeps
    tlast = time()
    while k < n
        if budget !== nothing && !isempty(rows) && k > done_sweeps
            # the next sweep from the last one, scaled by the schedule's chi (not the chi reached: from a product
            # state the first sweep ends far below it, and wall x (128 / 8)^3 stopped a width-6 run after one sweep)
            pred = rows[end]["wall_s"] * max(1.0, chis[k + 1] / max(chis[k], 1))^3
            if time() - t0 + pred > Float64(budget)
                stopped = true
                break
            end
        end
        k += 1
        o = opts(k)
        st.work .= 0
        maxerr, nmv, nbad = sweep!(st, true, o; stats = probe)
        DEVICE[].sync()
        tnow = time()
        E = energy_estimate(st) + offset
        Sb = bond_entropies(st)
        row = Dict{String,Any}("sweep" => k, "energy" => E, "max_discarded_weight" => maxerr,
                               "chi" => maximum(dim.(st.lb)), "wall_s" => tnow - tlast, "entropy" => sum(Sb) / st.L,
                               "S_bond0" => Sb[1], "mixer" => o.amp, "n_matvec_mean" => nmv, "n_eig_unconverged" => nbad,
                               "pool_used_bytes" => DEVICE[].pool_used(), "state_env_bytes" => held_bytes(st),
                               "matvec_peak_bytes" => st.work[1], "mixer_peak_bytes" => st.work[2])
        row["delta_E"] = isempty(rows) || rows[end]["energy"] === nothing ? nothing : E - rows[end]["energy"]
        push!(rows, row)
        tlast = tnow
        dE = row["delta_E"]
        println(stdout, "DMRGSUITE-LOG ", tag, @sprintf(" sweep %d/%d: chi %d, E/site %.12f, dE %s, max discarded weight %.3e, S(bond 0) %.6f, %.1f s",
                                                         k, n, row["chi"], E, dE === nothing ? "n/a" : @sprintf("%+.3e", dE),
                                                         maxerr, Sb[1], row["wall_s"]))
        flush(stdout)
        (k - last_ck >= ck_every) && checkpoint!()
        if converge && k >= min_sweeps && length(rows) > ce
            dEc = abs(rows[end]["energy"] - rows[end - ce]["energy"]) / ce
            dSc = abs(rows[end]["entropy"] - rows[end - ce]["entropy"]) / ce
            if dEc < E_tol && dSc < (S_tol > 0 ? S_tol : Inf)
                converged = true
                break
            end
        end
    end
    wall = time() - t0
    # canonical form: TeNPy's norm_test, then sweeps without optimization until it is below norm_tol
    norm_tol = Float64(getopt(sch, "norm_tol", 1e-8))
    nerr0 = norm_err(st, pinv_tol)
    nerr, nclean = nerr0, 0
    small = any(any(x -> x < cutoff, v) for v in st.lam)
    while (nerr > norm_tol || small) && nclean < Int(getopt(sch, "norm_tol_iter", 5))
        sweep!(st, false, opts(max(k, 1); optimize = false))
        nclean += 1
        nerr = norm_err(st, pinv_tol)
        small = false
    end
    DEVICE[].sync()
    k > last_ck && checkpoint!()
    out = job["out"]
    atomic_h5(out) do f
        write_state!(f, st, pinv_tol)
        HDF5.attributes(f)["energy"] = isempty(rows) ? NaN : Float64(rows[end]["energy"])
        HDF5.attributes(f)["norm_err"] = nerr
    end
    Sb = bond_entropies(st)
    for r in rows      # JSON: no NaN
        for (key, v) in r
            v isa AbstractFloat && !isfinite(v) && (r[key] = nothing)
        end
    end
    return Dict{String,Any}("energy" => isempty(rows) ? nothing : rows[end]["energy"], "sweeps" => rows,
                            "n_sweeps" => k, "resumed_at" => done_sweeps, "stopped_early" => stopped,
                            "converged" => converged, "chi" => [dim(x) for x in st.lb], "entropy" => Sb,
                            "norm_err_last_sweep" => nerr0, "norm_err" => nerr, "cleanup_sweeps" => nclean,
                            "wall_s" => wall, "setup_s" => setup_s, "eltype" => string(st.T), "qns" => st.qn,
                            "mpo_bond_dim" => maximum(dim.(st.wl)), "mpo_chi" => [dim(w) for w in st.wl],
                            "peak_state_env_bytes" => peak_held, "peak_pool_used_bytes" => peak_pool,
                            "device_mem_bytes" => DEVICE[].mem_used(), "maxrss_bytes" => Int(Sys.maxrss()),
                            "device" => DEVICE[].name, "out" => out, "checkpoint" => ckpt, "offload_envs" => st.offload,
                            "ages" => [st.ageL[1], st.ageR[st.L]])
end
