# Two small AC optimal power flow MPCCs with fixed volt-var (VV) and volt-watt (VW)
# inverter controls. They mix linear and nonlinear constraints, so the split
# constraint/Jacobian API is exercised on a realistic sparsity pattern.
#
# A fixed-voltage source at bus 1 feeds a load and an inverter at bus 2 through
# one series branch. VV prescribes the inverter's reactive power and VW caps its
# active power. Each curve knot v_k gets a hinge pair
#
#     r_k - s_k = v - v_k,    0 <= r_k ⟂ s_k >= 0,
#
# so r_k = max(v - v_k, 0) and a curve with values y and slopes σ is
# y_1 + Σ_k w_k r_k, with w = [σ_1; diff(σ); -σ_end]. The formulation follows
# the VV/VW examples moved to MPCCBenchmark.jl.

const VVVW_VV = ([0.94, 0.98, 1.02, 1.06], [0.3, 0.0, 0.0, -0.3])
const VVVW_VW = ([1.07, 1.12], [1.0, 0.2])
const VVVW_BRANCH = (r = 0.02, x = 0.08, rate = 1.5)
const VVVW_LOAD = (p = 0.4, q = 0.1)
const VVVW_INVERTER = (p_available = 0.8, smax = 1.0, qmin = -0.4, qmax = 0.4)

function vvvw_curve_value(curve, v)
    knots, values = curve
    v <= first(knots) && return first(values)
    v >= last(knots) && return last(values)
    k = searchsortedlast(knots, v)
    t = (v - knots[k]) / (knots[k+1] - knots[k])
    return (1 - t) * values[k] + t * values[k+1]
end

function vvvw_curve_weights(curve)
    knots, values = curve
    slopes = diff(values) ./ diff(knots)
    return [first(slopes); diff(slopes); -last(slopes)]
end

# Variable layout: v2, θ2, pg, qg, p, q, r (6 hinges), s (6 hinges).
const VVVW_V, VVVW_THETA, VVVW_PG, VVVW_QG, VVVW_P, VVVW_Q = 1:6
const VVVW_KNOTS = [VVVW_VV[1]; VVVW_VW[1]]
const VVVW_R = 6 .+ (1:length(VVVW_KNOTS))
const VVVW_S = VVVW_R[end] .+ (1:length(VVVW_KNOTS))

function vvvw_branch_power(vf, vt, delta)
    z2 = VVVW_BRANCH.r^2 + VVVW_BRANCH.x^2
    g, b = VVVW_BRANCH.r / z2, -VVVW_BRANCH.x / z2
    p = g * vf^2 - vf * vt * (g * cos(delta) + b * sin(delta))
    q = -b * vf^2 - vf * vt * (g * sin(delta) - b * cos(delta))
    return p, q
end

"""Build the MPCC for a given source voltage magnitude `e`."""
function vvvw_opf_model(::Type{T}, e) where {T}
    nh = length(VVVW_KNOTS)
    nvar = 6 + 2 * nh
    lvar = fill(T(-Inf), nvar)
    uvar = fill(T(Inf), nvar)
    lvar[VVVW_V], uvar[VVVW_V] = 0.88, 1.18
    lvar[VVVW_THETA], uvar[VVVW_THETA] = -0.3, 0.3
    lvar[VVVW_PG], uvar[VVVW_PG] = -2, 2
    lvar[VVVW_QG], uvar[VVVW_QG] = -2, 2
    lvar[VVVW_P], uvar[VVVW_P] = 0, VVVW_INVERTER.p_available
    lvar[VVVW_Q], uvar[VVVW_Q] = VVVW_INVERTER.qmin, VVVW_INVERTER.qmax
    lvar[VVVW_R] .= 0
    lvar[VVVW_S] .= 0
    x0 = zeros(T, nvar)
    x0[VVVW_V] = 1

    # Linear rows: one hinge definition per knot, then the VV equality and VW cap.
    rows, cols, vals = Int[], Int[], T[]
    nlin = nh + 2
    lcon = fill(T(-Inf), nlin + 7)
    ucon = fill(T(Inf), nlin + 7)
    for h in 1:nh
        append!(rows, [h, h, h])
        append!(cols, [VVVW_R[h], VVVW_S[h], VVVW_V])
        append!(vals, T[1, -1, -1])
        lcon[h] = ucon[h] = -VVVW_KNOTS[h]
    end
    vv_hinges, vw_hinges = VVVW_R[1:4], VVVW_R[5:6]
    for (row, index, curve, hinges) in
        ((nh + 1, VVVW_Q, VVVW_VV, vv_hinges), (nh + 2, VVVW_P, VVVW_VW, vw_hinges))
        append!(rows, fill(row, 1 + length(hinges)))
        append!(cols, [index; hinges])
        append!(vals, [one(T); -T.(vvvw_curve_weights(curve))])
        ucon[row] = first(curve[2])
    end
    lcon[nh+1] = ucon[nh+1]

    # Nonlinear rows: P/Q balance at both buses, inverter capability, branch ratings.
    lcon[nlin+1:nlin+4] .= 0
    ucon[nlin+1:nlin+4] .= 0
    ucon[nlin+5] = VVVW_INVERTER.smax^2
    ucon[nlin+6] = ucon[nlin+7] = VVVW_BRANCH.rate^2
    function c(x)
        v, θ = x[VVVW_V], x[VVVW_THETA]
        pf, qf = vvvw_branch_power(e, v, -θ)
        pt, qt = vvvw_branch_power(v, e, θ)
        return [
            x[VVVW_PG] - pf,
            x[VVVW_QG] - qf,
            x[VVVW_P] - VVVW_LOAD.p - pt,
            x[VVVW_Q] - VVVW_LOAD.q - qt,
            x[VVVW_P]^2 + x[VVVW_Q]^2,
            pf^2 + qf^2,
            pt^2 + qt^2,
        ]
    end
    nlp = ADNLPModel(x -> x[VVVW_PG], x0, lvar, uvar, rows, cols, vals, c, lcon, ucon)
    return MPCCModel(nlp, collect(VVVW_R), collect(VVVW_S))
end

"""A feasible point with bus 2 at voltage `v`, computed with complex phasors.

The source voltage is chosen so that bus 2 sits at `v` when the inverter follows
both curves; it is independent of the polar expressions inside the model.
"""
function vvvw_reference(::Type{T}, v) where {T}
    p = min(VVVW_INVERTER.p_available, vvvw_curve_value(VVVW_VW, v))
    q = vvvw_curve_value(VVVW_VV, v)
    z = complex(VVVW_BRANCH.r, VVVW_BRANCH.x)
    s2 = complex(p - VVVW_LOAD.p, q - VVVW_LOAD.q)  # net injection at bus 2
    current = conj(s2 / v)                           # bus 2 → bus 1, V2 = v
    v1 = v - z * current
    e, θ2 = abs(v1), -angle(v1)
    s1 = -v1 * conj(current)                         # source injection (rotation invariant)
    x = zeros(T, 6 + 2 * length(VVVW_KNOTS))
    x[VVVW_V], x[VVVW_THETA] = v, θ2
    x[VVVW_PG], x[VVVW_QG] = real(s1), imag(s1)
    x[VVVW_P], x[VVVW_Q] = p, q
    x[VVVW_R] .= max.(v .- VVVW_KNOTS, 0)
    x[VVVW_S] .= max.(VVVW_KNOTS .- v, 0)
    return T(e), x, (p = T(p), q = T(q))
end

function vvvw_fd_jacobian(c, x; step = 1e-6)
    return hcat(map(eachindex(x)) do i
        xp, xm = copy(x), copy(x)
        xp[i] += step
        xm[i] -= step
        (c(xp) - c(xm)) / (2 * step)
    end...)
end

@testset "Volt-var/volt-watt AC OPF" begin
    # Curtailment: VW caps P below availability. Reactive injection: VV on a ramp.
    @testset "$name ($T)" for (name, v) in (("curtailment", 1.09), ("reactive injection", 0.96)),
        T in (Float64, Float32)

        e, x, target = vvvw_reference(T, v)
        mpcc = vvvw_opf_model(T, e)
        tol = T == Float64 ? 1e-10 : 1e-5

        @test get_nvar(mpcc) == 18
        @test get_ncon(mpcc) == 15
        @test get_nlin(mpcc) == 8
        @test get_nnln(mpcc) == 7
        @test get_ncc(mpcc) == 6
        @test is_vertical(mpcc)
        @test sort(get_cc_var_indices(mpcc)) == [collect(VVVW_R); collect(VVVW_S)]

        # The independent reference is feasible and follows both curves.
        @test all(get_lvar(mpcc) .- tol .<= x .<= get_uvar(mpcc) .+ tol)
        cx = cons(mpcc, x)
        @test all(get_lcon(mpcc) .- tol .<= cx .<= get_ucon(mpcc) .+ tol)
        @test comp_residual(mpcc, x) <= tol
        @test x[VVVW_Q] ≈ target.q
        @test x[VVVW_P] ≈ target.p
        vw_cap = get_ucon(mpcc)[get_lin(mpcc)[end]]
        if name == "curtailment"
            @test target.p < VVVW_INVERTER.p_available
            @test cx[get_lin(mpcc)[end]] ≈ vw_cap atol = tol  # VW binding
        else
            @test target.p == T(VVVW_INVERTER.p_available)
            @test 0 < target.q < first(VVVW_VV[2])            # on the injection ramp
        end

        # Complementarity Jacobians are unit rows on the hinge variables.
        @test jac_comp_left(mpcc, x) ≈ sparse(1:6, VVVW_R, ones(T, 6), 6, 18)
        @test jac_comp_right(mpcc, x) ≈ sparse(1:6, VVVW_S, ones(T, 6), 6, 18)

        # Split constraint and Jacobian evaluations agree with the full ones.
        J = jac(mpcc, x)
        @test cons_lin(mpcc, x) ≈ cx[get_lin(mpcc)]
        @test cons_nln(mpcc, x) ≈ cx[get_nln(mpcc)]
        @test jac_lin(mpcc, x) ≈ J[get_lin(mpcc), :]
        @test jac_nln(mpcc, x) ≈ J[get_nln(mpcc), :]
        u = T.(range(-1, 1; length = 18))
        @test jprod_lin(mpcc, x, u) ≈ J[get_lin(mpcc), :] * u
        @test jprod_nln(mpcc, x, u) ≈ J[get_nln(mpcc), :] * u
        @test jtprod_lin(mpcc, x, ones(T, 8)) ≈ J[get_lin(mpcc), :]' * ones(T, 8)
        @test jtprod_nln(mpcc, x, ones(T, 7)) ≈ J[get_nln(mpcc), :]' * ones(T, 7)

        if T == Float64
            @test Matrix(J) ≈ vvvw_fd_jacobian(z -> cons(mpcc, z), x) atol = 1e-6
            y = collect(range(-1.0, 1.0; length = 15))
            lagrangian_grad(z) = grad(mpcc, z) + jtprod(mpcc, z, y)
            H = hess(mpcc, x, y)
            @test tril(Matrix(H)) ≈ tril(vvvw_fd_jacobian(lagrangian_grad, x)) atol = 1e-6
        end
    end
end
