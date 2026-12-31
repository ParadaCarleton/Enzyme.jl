module OldWorldTests

using Enzyme
using Test

const COUNT = Ref(0)

# The function that a test changes, and what it changes it to: 2x becomes 5x.
const CHANGED = :(@noinline innermost(x::Float64)::Float64 = 5x)

"""
A new module, none of whose functions is compiled: a function `outer` that calls the one a
test changes through another one, and each way to differentiate it.
"""
function fresh_module()
    COUNT[] += 1
    return Core.eval(
        @__MODULE__, Expr(
            :toplevel, :(
                module $(Symbol(:Fresh, COUNT[]))
                using Enzyme
                using Enzyme: EnzymeRules
                @noinline innermost(x::Float64)::Float64 = 2x
                @noinline middle(x::Float64)::Float64 = innermost(x) + 1
                outer(x::Float64)::Float64 = middle(x) * x
                reverse_level(x::Float64) = last(autodiff(ReverseWithPrimal, Const(outer), Active, Active(x)))
                forward_level(x::Float64) = last(autodiff(ForwardWithPrimal, Const(outer), Duplicated(x, 1.0)))
                function split_level(x::Float64)
                    forward, _ = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(outer)}, Active, Active{Float64})
                    return forward(Const(outer), Active(x))[2]
                end
                nested_slope(x::Float64) = only(first(autodiff_deferred(Reverse, Const(outer), Active, Active(x))))
                # Names its return type, so Enzyme does not ask inference for it.
                named_type_slope(x::Float64) = only(autodiff_deferred(Forward, Const(outer), Duplicated{Float64}, Duplicated(x, 1.0)))
                second_slope(x::Float64) = only(autodiff(Forward, Const(nested_slope), Duplicated(x, 1.0)))
                function threaded!(results::Vector{Float64}, inputs::Vector{Float64})
                    Threads.@threads for i in eachindex(inputs)
                        results[i] = outer(inputs[i])
                    end
                    return nothing
                end
                function threaded_reverse_slope(x::Float64)
                    slopes = [0.0]
                    autodiff(Reverse, Const(threaded!), Const, Duplicated([0.0], [1.0]), Duplicated([x], slopes))
                    return only(slopes)
                end
                function threaded_forward_slope(x::Float64)
                    slopes = [0.0]
                    autodiff(Forward, Const(threaded!), Const, Duplicated([0.0], slopes), Duplicated([x], [1.0]))
                    return only(slopes)
                end
                # Its rule says that the slope is `innermost(x)`.
                @noinline ruled(x::Float64)::Float64 = x
                function EnzymeRules.augmented_primal(config, ::Const{typeof(ruled)}, ::Type{<:Active}, x::Active)
                    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? ruled(x.val) : nothing, nothing, nothing)
                end
                EnzymeRules.reverse(config, ::Const{typeof(ruled)}, d::Active, tape, x::Active) = (innermost(x.val) * d.val,)
                function threaded_ruled!(results::Vector{Float64}, inputs::Vector{Float64})
                    Threads.@threads for i in eachindex(inputs)
                        results[i] = ruled(inputs[i])
                    end
                    return nothing
                end
                function threaded_rule_slope(x::Float64)
                    slopes = [0.0]
                    autodiff(Reverse, Const(threaded_ruled!), Const, Duplicated([0.0], [1.0]), Duplicated([x], slopes))
                    return only(slopes)
                end
                end
            )
        )
    )
end

outer(x) = (2x + 1) * x
changed_outer(x) = (5x + 1) * x

"""
A new module whose functions a test changes while their derivatives compile. Each of
`innermost`, `helper` and `outer` has a special method that gives 2x and a general one that
gives 5x, so to delete the special one changes the function.

Enzyme asks the hook `inactive_type` about the type `Held` while it differentiates `outer`. The
hook deletes the method in `DELETED`, which stands in for a change on another thread.
"""
function module_changed_by_compilation()
    COUNT[] += 1
    return Core.eval(
        @__MODULE__, Expr(
            :toplevel, :(
                module $(Symbol(:Fresh, COUNT[]))
                using Enzyme
                using Enzyme: EnzymeRules
                const DELETED = Ref{Union{Nothing, Method}}(nothing)
                struct Held
                    level::Float64
                end
                function EnzymeRules.inactive_type(::Type{Held})
                    method = DELETED[]
                    DELETED[] = nothing
                    method === nothing || Base.delete_method(method)
                    return false
                end
                unrelated(x::Real)::Float64 = 5x
                unrelated(x::Float64)::Float64 = 2x
                @noinline innermost(x::Real)::Float64 = 5x
                @noinline innermost(x::Float64)::Float64 = 2x
                @noinline unheld(held::Held)::Float64 = innermost(held.level)
                # Its rule says that the slope is `helper(x)`, whatever the function gives.
                @noinline ruled(x::Float64)::Float64 = x
                @noinline helper(x::Real)::Float64 = 5x
                @noinline helper(x::Float64)::Float64 = 2x
                @noinline function EnzymeRules.augmented_primal(config, ::Const{typeof(ruled)}, ::Type{<:Active}, x::Active)
                    return EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(config) ? ruled(x.val) : nothing, nothing, nothing)
                end
                @noinline EnzymeRules.reverse(config, ::Const{typeof(ruled)}, d::Active, tape, x::Active) = (helper(x.val) * d.val,)
                @noinline function EnzymeRules.forward(config, ::Const{typeof(ruled)}, ::Type{<:Any}, x::Duplicated)
                    slope = helper(x.val) * x.dval
                    return EnzymeRules.needs_primal(config) ? Duplicated(ruled(x.val), slope) : slope
                end
                outer(x::Real)::Float64 = 5 * unheld(Held(x)) + ruled(x)
                outer(x::Float64)::Float64 = 2 * unheld(Held(x)) + ruled(x)
                reverse_slope(x::Float64) = only(first(autodiff(Reverse, Const(outer), Active, Active(x))))
                forward_slope(x::Float64) = only(autodiff(Forward, Const(outer), Duplicated(x, 1.0)))
                deferred_slope(x::Float64) = only(first(autodiff_deferred(Reverse, Const(outer), Active, Active(x))))
                end
            )
        )
    )
end

# What each way gives before the change and after it, at 1.5.
const WAYS = (;
    reverse_level = (outer(1.5), changed_outer(1.5)),
    forward_level = (outer(1.5), changed_outer(1.5)),
    split_level = (outer(1.5), changed_outer(1.5)),
    nested_slope = (4 * 1.5 + 1, 10 * 1.5 + 1),
    named_type_slope = (4 * 1.5 + 1, 10 * 1.5 + 1),
    second_slope = (4.0, 10.0),
    threaded_reverse_slope = (4 * 1.5 + 1, 10 * 1.5 + 1),
    threaded_forward_slope = (4 * 1.5 + 1, 10 * 1.5 + 1),
    threaded_rule_slope = (2 * 1.5, 5 * 1.5),
)

"""The code instances of the thunks for `f`, or of another function that Enzyme generates, that hold in the newest world."""
function open_thunks(f, generated = Enzyme.Compiler.thunk)
    return [
        ci for method in methods(generated) for mi in Base.specializations(method)
            if mi !== nothing && occursin(string(typeof(f)), string(mi.specTypes))
            for ci in (isdefined(mi, :cache) ? (mi.cache,) : ()) if ci.max_world == typemax(UInt)
    ]
end

# A task keeps the world it started in. When a function changes meanwhile, the task may still
# be the first one to need a derivative of the old code.
@testset "a derivative compiled in an old world: $way" for (way, (before, after)) in pairs(WAYS)
    own = fresh_module()
    derivative = @invokelatest getglobal(own, way)
    old_world = Base.get_world_counter()
    Core.eval(own, CHANGED)
    @test Base.invoke_in_world(old_world, derivative, 1.5) ≈ before
    @test @invokelatest(derivative(1.5)) ≈ after
    # The old code still serves the old world.
    @test Base.invoke_in_world(old_world, derivative, 1.5) ≈ before
end

@testset "a change ends a derivative: $way" for (way, (before, after)) in pairs(WAYS)
    own = fresh_module()
    derivative = @invokelatest getglobal(own, way)
    @test @invokelatest(derivative(1.5)) ≈ before
    Core.eval(own, CHANGED)
    @test @invokelatest(derivative(1.5)) ≈ after
end

@testset "a return type inferred in an old world" begin
    own = fresh_module()
    Core.eval(own, :(untyped(x) = innermost(x)))
    g = @invokelatest getglobal(own, :untyped)
    return_type(world) = Base.invoke_in_world(world, Enzyme.Compiler.primal_return_type, Reverse, typeof(g), Tuple{Float64})
    old_world = Base.get_world_counter()
    Core.eval(own, :(@noinline innermost(x::Float64)::Float32 = 5x))
    @test return_type(old_world) === Float64
    @test return_type(Base.get_world_counter()) === Float32
end

# Most old worlds differ from the newest one by unrelated methods alone.
@testset "an old world without a change of the code shares its derivative: $way" for (way, generated) in (
        :reverse_level => Enzyme.Compiler.thunk, :nested_slope => Enzyme.Compiler.deferred_id_codegen, :return_type => Enzyme.Compiler.primal_return_type,
    )
    own = fresh_module()
    Core.eval(own, :(return_type(x) = Enzyme.Compiler.primal_return_type(Reverse, typeof(outer), Tuple{typeof(x)}) === Float64))
    derivative = @invokelatest getglobal(own, way)
    f = @invokelatest getglobal(own, :outer)
    before, after = way === :return_type ? (true, false) : WAYS[way]
    old_world = Base.get_world_counter()
    Core.eval(own, :(unrelated() = 1))
    @test Base.invoke_in_world(old_world, derivative, 1.5) ≈ before
    @test length(open_thunks(f, generated)) == 1
    compiled = only(open_thunks(f, generated))
    @test @invokelatest(derivative(1.5)) ≈ before
    @test only(open_thunks(f, generated)) === compiled
    # A later change is still followed.
    Core.eval(own, way === :return_type ? :(outer(x::Float64)::Float32 = 5x) : CHANGED)
    @test @invokelatest(derivative(1.5)) ≈ after
end

# A caller of a derivative ends in the old world only if the derivative does.
@testset "the caller of a derivative is shared too" begin
    own = fresh_module()
    derivative = @invokelatest getglobal(own, :reverse_level)
    old_world = Base.get_world_counter()
    Core.eval(own, :(unrelated() = 1))
    @test Base.invoke_in_world(old_world, derivative, 1.5) ≈ outer(1.5)
    @test Base.method_instance(derivative, (Float64,)).cache.max_world == typemax(UInt)
end

# The compiler puts `outer` into the body of the loop, so that body alone depends on it.
@testset "a function inside the body of a threaded loop changes: $way" for way in (:threaded_reverse_slope, :threaded_forward_slope)
    own = fresh_module()
    derivative = @invokelatest getglobal(own, way)
    @test @invokelatest(derivative(1.5)) ≈ 4 * 1.5 + 1
    Core.eval(own, :(outer(x::Float64)::Float64 = 3 * middle(x)))
    @test @invokelatest(derivative(1.5)) ≈ 3 * 2
end

@testset "a function gets its method after a call: $way" for (way, answer) in (
        :slope => 2.0, :deferred => 2.0, :return_type => Float64, :instance => :empty,
    ), old_first in (false, true)
    own = fresh_module()
    Core.eval(
        own, quote
            function empty end
            slope(x) = only(first(autodiff(Reverse, Const(empty), Active, Active(x))))
            deferred(x) = only(first(autodiff_deferred(Reverse, Const(empty), Active, Active(x))))
            return_type(x) = Enzyme.Compiler.primal_return_type(Reverse, typeof(empty), Tuple{typeof(x)})
            instance(x) = Enzyme.my_methodinstance(Reverse, typeof(empty), Tuple{typeof(x)}).def.name
        end
    )
    call = @invokelatest getglobal(own, way)
    old_world = Base.get_world_counter()
    old_first && Core.eval(own, :(empty(x::Float64) = 2x))
    @test_throws MethodError Base.invoke_in_world(old_world, call, 1.5)
    old_first || Core.eval(own, :(empty(x::Float64) = 2x))
    @test @invokelatest(call(1.5)) == answer
end

@testset "a deferred call of a constant function says so" begin
    own = fresh_module()
    Core.eval(own, :(constant(x) = 1; deferred(x) = autodiff_deferred(Reverse, Const(constant), Active, Active(x))))
    @test_throws "guaranteed to be constant" @invokelatest(getglobal(own, :deferred)(1.5))
end

# A function may also change on another thread while its derivative compiles.
# The slope at 1.5 is 2 * 2 + 2 * 1.5, from `outer`, `innermost` and `helper`.
@testset "$name changes while the derivative compiles: $way" for way in (:reverse_slope, :forward_slope), (name, after) in (
        :outer => 5 * 2 + 2 * 1.5, :innermost => 2 * 5 + 2 * 1.5, :helper => 2 * 2 + 5 * 1.5,
    )
    own = module_changed_by_compilation()
    derivative = @invokelatest getglobal(own, way)
    own.DELETED[] = which(@invokelatest(getglobal(own, name)), Tuple{Float64})
    old_world = Base.get_world_counter()
    @test Base.invoke_in_world(old_world, derivative, 1.5) ≈ 2 * 2 + 2 * 1.5
    @test own.DELETED[] === nothing
    @test Base.get_world_counter() > old_world
    @test @invokelatest(derivative(1.5)) ≈ after
    @test Base.invoke_in_world(old_world, derivative, 1.5) ≈ 2 * 2 + 2 * 1.5
end

@testset "a rule's helper changes before the derivative compiles in an old world: $way" for way in (:reverse_slope, :forward_slope)
    own = module_changed_by_compilation()
    derivative = @invokelatest getglobal(own, way)
    old_world = Base.get_world_counter()
    Base.delete_method(which(@invokelatest(getglobal(own, :helper)), Tuple{Float64}))
    @test Base.invoke_in_world(old_world, derivative, 1.5) ≈ 2 * 2 + 2 * 1.5
    @test @invokelatest(derivative(1.5)) ≈ 2 * 2 + 5 * 1.5
end

# A deferred call that runs on the host compiles its derivative after its generator has
# returned. The edges of that compilation are lost.
@testset "a rule's helper changes after a deferred call on the host" begin
    own = module_changed_by_compilation()
    derivative = @invokelatest getglobal(own, :deferred_slope)
    @test @invokelatest(derivative(1.5)) ≈ 2 * 2 + 2 * 1.5
    Base.delete_method(which(@invokelatest(getglobal(own, :helper)), Tuple{Float64}))
    @test_broken @invokelatest(derivative(1.5)) ≈ 2 * 2 + 5 * 1.5
end

@testset "a type becomes inactive after a deferred call on the host" begin
    own = module_changed_by_compilation()
    derivative = @invokelatest getglobal(own, :deferred_slope)
    @test @invokelatest(derivative(1.5)) ≈ 2 * 2 + 2 * 1.5
    Core.eval(own, :(EnzymeRules.inactive_type(::Type{Held}) = true))
    @test_broken @invokelatest(derivative(1.5)) ≈ 2 * 1.5
end

@testset "a derivative ends when its primal gets the hint $hint" for hint in (:has_readonly_rule, :has_attribute_preserving_rule)
    own = module_changed_by_compilation()
    @test @invokelatest(getglobal(own, :reverse_slope)(1.5)) ≈ 2 * 2 + 2 * 1.5
    @test length(open_thunks(@invokelatest(getglobal(own, :outer)))) == 1
    Core.eval(own, :(EnzymeRules.$hint(::typeof(unheld), args...) = true))
    @test isempty(open_thunks(@invokelatest(getglobal(own, :outer))))
end

# Other threads define methods all the time. A compilation takes long, so a derivative that
# ended with each of them would compile again and again.
@testset "an unrelated change while the derivative compiles does not end it" begin
    own = module_changed_by_compilation()
    derivative = @invokelatest getglobal(own, :reverse_slope)
    own.DELETED[] = which(@invokelatest(getglobal(own, :unrelated)), Tuple{Float64})
    @test @invokelatest(derivative(1.5)) ≈ 2 * 2 + 2 * 1.5
    @test own.DELETED[] === nothing
    @test length(open_thunks(@invokelatest(getglobal(own, :outer)))) == 1
end

end # module OldWorldTests
