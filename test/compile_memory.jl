using Enzyme
using Libdl
using Test

"Match the field order of glibc's `struct mallinfo2`."
struct Mallinfo2
    arena::Csize_t
    ordblks::Csize_t
    smblks::Csize_t
    hblks::Csize_t
    hblkhd::Csize_t
    usmblks::Csize_t
    fsmblks::Csize_t
    uordblks::Csize_t
    fordblks::Csize_t
    keepcost::Csize_t
end

"Tell whether the C library counts its allocations: glibc does since 2.33."
function counts_allocations()::Bool
    Sys.islinux() || return false
    library = dlopen("libc.so.6"; throw_error = false)
    library === nothing && return false
    try
        return dlsym(library, :mallinfo2; throw_error = false) !== nothing
    finally
        dlclose(library)
    end
end

"Return the bytes that C code holds after a full collection."
function held_bytes()::Int
    GC.gc()
    counts = ccall(:mallinfo2, Mallinfo2, ())
    return Int(counts.uordblks + counts.hblkhd)
end

"Compile the reverse derivative of a new function, a sum of `terms` terms."
function compile_new_derivative(number::Integer, terms::Integer)::Nothing
    name = Symbol(:compiled_for_memory_, terms, :_, number)
    summands = map(1:terms) do term
        place = mod1(term, 8)
        :(sin(x[$place] * $(number + term / 7)) * exp(-x[$(mod1(3 * term, 8))] / $term) + sum(abs2, view(x, 1:$place)))
    end
    operation = @eval $name(x) = +($(summands...), 0.0)
    x = collect(range(0.1, 0.8; length = 8))
    Base.invokelatest(autodiff, Reverse, operation, Active, Duplicated(x, zero(x)))
    return nothing
end

"Return the mean C memory that a compiled derivative of `terms` terms leaves behind."
function kept_bytes(terms::Integer; warmup::Integer, compiled::Integer)::Float64
    # The first compilations fill tables that every later one uses.
    foreach(number -> compile_new_derivative(number, terms), 1:warmup)
    before = held_bytes()
    foreach(number -> compile_new_derivative(number, terms), (warmup + 1):(warmup + compiled))
    return (held_bytes() - before) / compiled
end

@testset "a compiled derivative keeps little C memory" begin
    if counts_allocations()
        # A target machine that nobody frees keeps 0.7 MB, and the type trees keep 0.09 MB.
        @test kept_bytes(1; warmup = 5, compiled = 20) < 100_000
        # The type analysis of this larger function keeps 0.7 MB.
        @test kept_bytes(60; warmup = 2, compiled = 10) < 700_000
    else
        @test_skip "the C library does not count its allocations"
    end
end
