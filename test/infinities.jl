using Enzyme, Test

# A step whose number is `-Inf` is skipped, as with a log weight of a member who is absent. The
# reverse pass evaluates that number again to know whether the step was taken.
@inline present(numbers, live, i) = Float64(live[i] ? numbers[i] : typemin(eltype(numbers)))

function largest_of_bins(numbers, live, slots)
    bins = fill(-Inf, 2)
    for (; x, slot) in Iterators.map(i -> (; x = present(numbers, live, i), slot = slots[i]), eachindex(live))
        x == -Inf && continue
        bins[slot] = x > bins[slot] ? x : bins[slot]
    end
    return exp(bins[1]) + exp(bins[2])
end

# The slope of the largest live number of each bin is its exponential, and every other slope is zero.
function expected_slopes(numbers, live, slots)
    slopes = zero(numbers)
    for slot in 1:2
        own = [i for i in eachindex(live) if live[i] && slots[i] == slot]
        isempty(own) && continue
        top = own[argmax(numbers[own])]
        slopes[top] = exp(numbers[top])
    end
    return slopes
end

@testset "A comparison with infinity survives in the reverse pass" begin
    patterns = vec(collect(Iterators.product(ntuple(_ -> (false, true), 4)...)))
    for T in (Float32, Float64)
        numbers = T[0.3, -0.7, 1.1, 0.4]
        right = map(Iterators.product(patterns, patterns)) do (alive, second)
            live, slots = collect(alive), 1 .+ collect(second)
            moved = Duplicated(numbers, zero(numbers))
            Enzyme.autodiff(Reverse, Const(largest_of_bins), Active, moved, Const(live), Const(slots))
            return isapprox(moved.dval, expected_slopes(numbers, live, slots); rtol = 1.0e-5)
        end
        @test count(right) == 256
    end
end
