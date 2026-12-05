# The ITensorMPS backend's process (dmrg_suite).
#
#   julia --project=<this folder> driver.jl --serve [--device gpu]     # the Python backend's session: one job path per
#                                                                       # stdin line; answers DMRGSUITE-DONE <path> or
#                                                                       # DMRGSUITE-ERROR <path> on stdout
#   julia --project=<this folder> driver.jl [--device gpu] JOB.json    # one job; a "run" job writes the suite's HDF5
#
# A job is a JSON object with "verb" (info, ground_state, measure, evolve, kick_quench, dense, energy_of_state, free,
# run, entanglement, expect_products, export_mps) and
# "result" (where the result JSON goes). Errors go to "result" as {"error": ...}. On --device gpu the driver loads
# CUDA.jl first and every tensor lives on the GPU (DMRGSuiteJL.use_gpu!).
const ARGS_ = copy(ARGS)
const DEVICE_NAME = let i = findfirst(==("--device"), ARGS_)
    i === nothing ? get(ENV, "DMRG_SUITE_DEVICE", "cpu") : ARGS_[i + 1]
end
DEVICE_NAME in ("cpu", "gpu") || error("--device cpu|gpu, not $DEVICE_NAME")
if DEVICE_NAME == "gpu"
    using CUDA
    import cuTENSOR
end
include(joinpath(@__DIR__, "src", "DMRGSuiteJL.jl"))
using .DMRGSuiteJL
import JSON3
DEVICE_NAME == "gpu" && DMRGSuiteJL.use_gpu!(CUDA)

function write_json(path, obj)
    tmp = path * ".tmp$(getpid())"
    open(tmp, "w") do io
        JSON3.write(io, obj)
    end
    mv(tmp, path; force = true)
end

function handle(path)
    job = JSON3.read(read(path, String), Dict{String,Any})
    out = get(job, "result", replace(path, r"\.json$" => "") * ".result.json")
    try
        res = DMRGSuiteJL.run_job(job)
        write_json(out, res)
        return true
    catch err
        msg = sprint(showerror, err, catch_backtrace())
        unsupported = err isa DMRGSuiteJL.Unsupported
        write_json(out, Dict("error" => msg, "unsupported" => unsupported))
        println(stderr, "dmrg_suite julia: job $path failed: ", first(msg, 4000))
        return false
    end
end

if "--serve" in ARGS_
    println("DMRGSUITE-READY ", DEVICE_NAME)
    flush(stdout)
    while !eof(stdin)
        line = strip(readline(stdin))
        isempty(line) && continue
        line == "quit" && break
        local ok = handle(String(line))
        println(ok ? "DMRGSUITE-DONE " : "DMRGSUITE-ERROR ", line)
        flush(stdout)
    end
else
    jobs = [a for a in ARGS_ if endswith(a, ".json")]
    isempty(jobs) && error("usage: driver.jl [--device cpu|gpu] (--serve | JOB.json ...)")
    ok = all([handle(j) for j in jobs])
    exit(ok ? 0 : 1)
end
