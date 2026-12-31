function _return_type_impl(interp::Core.Compiler.AbstractInterpreter, mi::Core.MethodInstance)::Type
    return @static if VERSION < v"1.11.0"
        code = Core.Compiler.get(Core.Compiler.code_cache(interp), mi, nothing)
        if code isa Core.Compiler.CodeInstance
            return code.rettype
        end
        result = Core.Compiler.InferenceResult(mi, Core.Compiler.typeinf_lattice(interp))
        Core.Compiler.typeinf(interp, result, :global)
        Core.Compiler.is_inferred(result) || return Any
        Core.Compiler.widenconst(Core.Compiler.ignorelimited(result.result))
    else
        something(Core.Compiler.typeinf_type(interp, mi), Any)
    end
end

function return_type(interp::Core.Compiler.AbstractInterpreter, mi::Core.MethodInstance)::Type
    return Enzyme._invoke_current_world(_return_type_impl, interp, mi)::Type
end

"""
    bound_by_code!(interp, mi, min_world, max_world)

Narrow the worlds to those that the code `interp` inferred for `mi` in its world holds in.

A generator that bakes in what it derived from that code (a derivative, a return type) has
to bound its result with them ([`bound_worlds!`](@ref)). The lookup of `mi` alone does not
do: the generator may run in a world that is no longer the newest one, for a task that
started before a function that `mi` calls was changed. The change is then in the past, so no
edge reports it, and Julia would use the result in the newest world. Inference knows of the
change, and ends the code of `mi` there.
"""
function bound_by_code!(
        interp::Core.Compiler.AbstractInterpreter, mi::Core.MethodInstance,
        min_world::Base.RefValue{UInt}, max_world::Base.RefValue{UInt}
    )
    code = Core.Compiler.get(Core.Compiler.code_cache(interp), mi, nothing)
    code isa Core.CodeInstance || return nothing
    min_world[] = max(min_world[], code.min_world)
    max_world[] = min(max_world[], code.max_world)
    return nothing
end

"""
    bound_by_primal!(mode, ft, tt, world, instances, min_world, max_world)

Narrow the worlds of what a generator made in `world` from the call of `ft` with `tt` and from
the code of `instances`. Those are its edges: the methods that Enzyme inferred itself, and since
Julia 1.12 the native code of the rules that the result calls. Call it once the result is made.

A function may change while the generator runs. The edges of the result are stored only after
the generator returns, so they do not report that change. So this looks the call up again, and
reads the worlds of the code again (`bound_by_code!`).

A change can also come between these answers and the storing of the edges. So the result is
said to hold up to the newest world from before the answers, and no further. Inference lifts
that bound when it stores the edges, if no newer world has come. That needs a Julia whose
inference knows the newest world inside a generator. Any other gives `typemax` here, and does
not lift a bound either.
"""
function bound_by_primal!(
        @nospecialize(mode::Mode), @nospecialize(ft::Type), @nospecialize(tt::Type), world::UInt, instances::Vector{Any},
        min_world::Base.RefValue{UInt}, max_world::Base.RefValue{UInt}
    )
    max_world[] = min(max_world[], Core.Compiler.get_world_counter())
    lo = Ref{UInt}(typemin(UInt))
    hi = Ref{UInt}(typemax(UInt))
    my_methodinstance(mode, ft, tt, world, lo, hi)
    min_world[] = max(min_world[], lo[])
    max_world[] = min(max_world[], hi[])
    interp = primal_interp_world(mode, world)
    for instance in instances
        if instance isa Core.MethodInstance
            bound_by_code!(interp, instance, min_world, max_world)
        elseif instance isa Core.CodeInstance
            min_world[] = max(min_world[], instance.min_world)
            max_world[] = min(max_world[], instance.max_world)
        end
    end
    return nothing
end

function primal_interp_world(
        @nospecialize(::ReverseMode),
        world::UInt
    )
    mode = Enzyme.API.DEM_ReverseModeCombined

    CT = @static if VERSION >= v"1.11.0-DEV.1552"
        EnzymeCacheToken(
            (GPUCompiler.GLOBAL_METHOD_TABLE,),
            world,
            false,
            true,
            true
        )
    else
        Enzyme.Compiler.GLOBAL_REV_CACHE
    end

    return Enzyme.Compiler.Interpreter.EnzymeInterpreter(CT, nothing, world, mode, true)
end

function primal_interp_world(
        @nospecialize(::ForwardMode),
        world::UInt
    )
    mode = Enzyme.API.DEM_ForwardMode

    CT = @static if VERSION >= v"1.11.0-DEV.1552"
        EnzymeCacheToken(
            (GPUCompiler.GLOBAL_METHOD_TABLE,),
            world,
            true,
            false,
            true
        )
    else
        Enzyme.Compiler.GLOBAL_FWD_CACHE
    end

    return Enzyme.Compiler.Interpreter.EnzymeInterpreter(CT, nothing, world, mode, true)
end

@inline primal_interp_world(
    @nospecialize(::ReverseModeSplit),
    world::UInt
) = primal_interp_world(Reverse, world)

function primal_return_type_world(
        @nospecialize(mode::Mode),
        world::UInt,
        @nospecialize(TT::Type),
    )::Type
    return Enzyme._invoke_current_world(
        Core.Compiler._return_type,
        primal_interp_world(mode, world),
        TT,
    )::Type
end

function primal_return_type_world(
        @nospecialize(mode::Mode),
        world::UInt,
        mi::Core.MethodInstance,
    )
    interp = primal_interp_world(mode, world)
    return return_type(interp, mi)
end

primal_return_type_world(
    @nospecialize(mode::Mode),
    world::UInt,
    @nospecialize(FT::Type),
    @nospecialize(TT::Type),
) = primal_return_type_world(mode, world, Tuple{FT, TT.parameters...})

function primal_return_type end

function primal_return_type_generator(world::UInt, source, self, @nospecialize(mode::Type), @nospecialize(ft::Type), @nospecialize(tt::Type))
    @nospecialize
    @assert Core.Compiler.isType(ft) && Core.Compiler.isType(tt)
    @assert mode <: Mode
    mode = mode()
    ft = ft.parameters[1]
    tt = tt.parameters[1]

    # validation
    ft <: Core.Builtin &&
        error("$(GPUCompiler.unsafe_function_from_type(ft)) is not a generic function")

    # look up the method
    min_world = Ref{UInt}(typemin(UInt))
    max_world = Ref{UInt}(typemax(UInt))

    mi = my_methodinstance(mode, ft, tt, world, min_world, max_world)

    slotnames = Core.svec(Symbol("#self#"), :mode, :ft, :tt)
    stub = Core.GeneratedFunctionStub(
        identity,
        slotnames,
        Core.svec(),
    )
    mi === nothing && return stub(world, source, :(throw(MethodError(ft, tt, $world))))

    result = primal_return_type_world(mode, world, mi)
    bound_by_primal!(mode, ft, tt, world, Any[mi], min_world, max_world)
    code = Any[Core.Compiler.ReturnNode(result)]
    # create an empty CodeInfo to return the result
    ci = create_fresh_codeinfo(primal_return_type, source, world, slotnames, code)
    ci.max_world = max_world[]

    ci.edges = Any[]
    # XXX: setting this edge does not give us proper method invalidation, see
    #      JuliaLang/julia#34962 which demonstrates we also need to "call" the kernel.
    #      invoking `code_llvm` also does the necessary codegen, as does calling the
    #      underlying C methods -- which GPUCompiler does, so everything Just Works.
    # Since Julia 1.12 the edge can be the inferred code itself. When a package image loads,
    # Julia then also checks the functions below `mi`.
    code = Core.Compiler.get(Core.Compiler.code_cache(primal_interp_world(mode, world)), mi, nothing)
    if VERSION >= v"1.12-" && code isa Core.CodeInstance
        push!(ci.edges, code)
    else
        add_edge!(ci.edges, mi)
    end

    return ci
end

# The generated wrapper `primal_return_type` is defined in src/late_generated.jl; see the note there.
