# function get_f(s::Vector{Bool}, i::Int, j::Int)    # Payoffs of i and j
#     f_i = 0.0
#     f_j = 0.0
#     if s[j]
#         f_i += 1.0
#         f_j -= c
#     end
#     if s[i]
#         f_i -= c
#         f_j += 1.0
#     end
#     return ϵ*f_i, ϵ*f_j
# end

function get_f_nonrec(r::Vector{Float64}, s::Vector{Bool}, i::Int, j::Int)
    f_i = 0.0
    f_j = 0.0
    m = min(1.0, r[i])
    if s[j]     # If j is cooperator
        f_i +=    p*r[i] + (1-p)*m
        f_j -= c*(p*r[i] + (1-p)*m)/r[i]
    end
    
    if s[i]
        f_i -= c*(p + (1-p)*m)
        f_j +=   (p + (1-p)*m)/r[i]
    end

    return ϵ*f_i, ϵ*f_j
end

# F[1,1] -> D-D, F[1,2] -> D-C, F[2,1] -> C-D, and F[2,2] -> C-C.
# function get_F()
#     return [0.0 1.0; -c 1.0-c]  # [D-D D-C; C-D C-C]
# end

function update_x_pair!(x::Vector{Float64}, r::Vector{Float64}, s::Vector{Bool}, i::Int, j::Int)    # i < j (neighbor on the 'right')
    ### r[i] == w[j]/w[i] == w[i+1]/w[i]
    ### x[i] == w[i](t+1)/w[i](t) ??
    # Used the fact  m/r[i] == min(1.0, 1/r[i])
    
    ### Standard YSM
    # m = min(1.0, r[i])
    # pf_i, pf_j = get_f(s, i, j)
    # dx_i = pf_i * m
    # dx_j = pf_j * m/r[i]
    
    ### Non-reciprocal Exch. (with 0<p<1)
    dx_i, dx_j = get_f_nonrec(r, s, i, j)

    x[i] += dx_i
    x[j] += dx_j
    return dx_i, dx_j
end

# function update_x!(x::Vector{Float64}, s::Vector{Bool}, r::Vector{Float64})    # x_i == (w_i)'/w_i
#     for i = eachindex(x)[2:end-1]
#         x[i] = 1.0 + get_f(s, i, i+1) * min(1.0, r[i]) + get_f(s, i, i-1) * min(1.0, 1/r[i-1])
#     end
#     x[1] = 1.0 + get_f(s, 1, 2) * min(1.0, r[1]) + get_f(s, 1, N) * min(1.0, 1/r[N])
#     x[N] = 1.0 + get_f(s, N, 1) * min(1.0, r[N]) + get_f(s, N, N-1) * min(1.0, 1/r[N-1])
# end


function update_r!(r::Vector{Float64}, x::Vector{Float64})
    for i = eachindex(x)[1:end-1]
        r[i] *= (x[i+1]/x[i])
    end
    r[N] *= (x[1]/x[N])
    return nothing
end


# P_L(r_i_1::Float64, r_i::Float64, x_i_1::Float64, x_i1::Float64) = 1.0 / (1.0 + exp(β*(r_i*(x_i1-1) - (x_i_1-1)/r_i_1)))
P_L(r_i_1::Float64, r_i::Float64, dx_i_1::Float64, dx_i1::Float64) = 1.0 / (1.0 + exp(β*(dx_i1*r_i - dx_i_1/r_i_1)))


# function update_strategy!(s::Vector{Bool}, i::Int, i_1::Int, i1::Int, x::Vector{Float64}, r::Vector{Float64}, random_number::Float64)
#     if random_number < P_L(r[i_1], r[i], x[i_1], x[i1])
#         s[i] = s[i_1]
#     else
#         s[i] = s[i1]
#     end
#     return nothing
# end

function update_strategy!(s::Vector{Bool}, i::Int, i_1::Int, i1::Int, dx_i_1::Float64, dx_i1::Float64, r::Vector{Float64}, random_number::Float64)
    if random_number < P_L(r[i_1], r[i], dx_i_1, dx_i1)
        s[i] = s[i_1]
        return i_1
    else
        s[i] = s[i1]
        return i1
    end
end

get_left(j::Int) = j-1 < 1 ? N : j-1
get_right(j::Int) = j+1 > N ? 1 : j+1

function update_ysm_game_pbc!(r::Vector{Float64}, s::Vector{Bool}, times::Vector{Int64}, save_time::Vector{Int64}, save_vectors::Bool)
    N_C = fill(-1, length(times))
    if save_vectors
        r_t = zeros(Float64, N, length(save_time))
        s_t = zeros(Bool, N, length(save_time))
    end
    x = ones(Float64, N)
    idx = [N-1; N; collect(1:N); 1; 2]
    rand_nums = rand(N)
    rand_ids = collect(1:N)
    # F = get_F()
    t0 = 1
    I = 1
    II = 1
    @inbounds for t = times
        @inbounds for tt = t0:t
            # ---------------------------------- {t → t+1} --------------------------------------- #
            # update_x!(x, s, r)
            x .= 1.0
            rand!(rand_nums)
            randperm!(rand_ids)
            for j = eachindex(s)
                i = rand_ids[j]
                i_1 = get_left(i);  i_2 = get_left(i_1);
                i1  = get_right(i); i2  = get_right(i1);

                _, dx_i_1  = update_x_pair!(x, r, s, i_2, i_1)
                dx_i_1a, _ = update_x_pair!(x, r, s, i_1, i )
                _, dx_i1   = update_x_pair!(x, r, s, i,   i1)
                dx_i1a, _  = update_x_pair!(x, r, s, i1,  i2)

                # update_strategy!(s, i, i_1, i1, x, r, rand_nums[j])
                _ = update_strategy!(s, i, i_1, i1, dx_i_1+dx_i_1a, dx_i1+dx_i1a, r, rand_nums[j])
            end
            update_r!(r, x)
            # ---------------------------------------------------------------------------------------- #
            if save_vectors & (tt in save_time)
                r_t[:, II] .= r
                s_t[:, II] .= s
                II += 1
            end
        end
        N_C[I] = sum(s)
        I += 1
        t0 = t + 1
    end
    if save_vectors
        return N_C, r_t, s_t
    else
        return N_C
    end
end


## Initial condition is 2-domain.
"""
# Keeps track of two domain positions (p1 and p2) where 1 <= p <= N.
# Velocities (v1 and v2) are obtained from the r values in the vicinities of p1 (and p2)
# Save r fields (of size N) at each time.
# Later, I can calculate v fields (at each time) from it.

"""
function update_ysm_game_pbc_2dm!(r::Vector{Float64}, s::Vector{Bool}, times::Vector{Int64}, save_time::Vector{Int64}, save_vectors::Bool)
    N_C = fill(-1, length(times))
    if save_vectors
        r_t = zeros(Float64, N, length(save_time))
        s_t = zeros(Bool, N, length(save_time))
    end
    # r_N1_t = ones(Float64, length(times), 2)    # r[N] = w[1]/w[N] and r[1] = w[2]/w[1] for t ∈ times
    x1_t = fill(-1.0, length(times))
    x = ones(Float64, N)
    bd = [1; Int(N/2)]
    bd_t = zeros(Int, length(times), 2)
    rbd_t = zeros(Float64, length(times), 6)
    bd_prev = copy(bd)

    # bd_min = zeros(Int, length(times), 2)     # 'minimum' of boundary position left(1) and right(2)
    # bd_max = zeros(Int, length(times), 2)     # 'maximum' of boundary position left(1) and right(2)
    # bd_min[:, 1] = 1; bd_max[:, 1] = 1
    # bd_min[:, 2] = Int(N/2); bd_max[:, 2] = Int(N/2)

    t_overlap = zeros(Int, 2)   # First times when bd[1] is on where B[2] > 0, and when bd[2] is on B[1] > 0.

    # B_x Sojourn times at x(t)
    B = fill(0, N, 2)
    B[bd[1], 1] = 1
    B[bd[2], 2] = 1
    B_x = zeros(Int, length(times), 2)
    Bx_max_temp = [1, 1]
    Bx_max = [0, 0]

    B_mean = zeros(Float64, length(times), 2)   # Average of B for N/2 <= i <= N (each boundary)
    t_fix = zeros(Int, 1)

    # r_x = Wealth ratio at x(t)
    r_x = zeros(Float64, length(times), 4)   #  [r_{x-1}(left), r_{x}(left), r_{x-1}(right), r_{x}(right)]

    # Count v < 0 at x_1(t) and v > 0 at x_2(t)
    count_v_pos = zeros(Int64, 2)   # {For boundary 1(left) and 2(right)}

    # v(t) at boundary positions
    # v_t = zeros(Float64, length(times), 2)
    v_PC_PD_t = zeros(Float64, length(times), 6)
    v = zeros(Float64, 2)
    PC_PD = zeros(Float64, 4)

    # F = get_F()

    rand_nums = rand(N)
    ids = collect(1:N)
    rand_ids = rand(ids, N)
    t0 = 1
    I = 1
    II = 1
    @inbounds for t = times
        @inbounds for tt = t0:t
            # ---------------------------------- Start of t → t+1 --------------------------------------- #
            # update_x!(x, s, r)
            x .= 1.0
            rand!(rand_nums)
            randperm!(rand_ids)
            for j = eachindex(s)
                i = rand_ids[j]
                si = s[i]
                i_1 = get_left(i);  i_2 = get_left(i_1);
                i1  = get_right(i); i2  = get_right(i1);

                _, dx_i_1  = update_x_pair!(x, r, s, i_2, i_1)
                dx_i_1a, _ = update_x_pair!(x, r, s, i_1, i )
                _, dx_i1   = update_x_pair!(x, r, s, i,   i1)
                dx_i1a, _  = update_x_pair!(x, r, s, i1,  i2)

                i_t = update_strategy!(s, i, i_1, i1, dx_i_1+dx_i_1a, dx_i1+dx_i1a, r, rand_nums[j])
                if si != s[i]
                    if (i == i_t+1) | ((i == 1) & (i_t == N))
                        if !s[i]
                            bd[1] = i+1
                            if i == N
                                bd[1] = 1
                            end

                        else
                            bd[2] = i
                        end
                    elseif (i+1 == i_t) | ((i == N) & (i_t == 1))
                        if s[i]
                            bd[1] = i
                        else
                            bd[2] = i-1

                            if i == 1
                                bd[2] = N
                            end
                        end
                    end
                end
            end
            # -------------------------------- End of t → t+1 ------------------------------------ #
            update_r!(r, x)
            B[bd[1], 1] += 1
            B[bd[2], 2] += 1
            Bx_max_temp[1] = max(Bx_max_temp[1], B[bd[1],1])
            Bx_max_temp[2] = max(Bx_max_temp[2], B[bd[2],2])

            # ---------------------------------------------------------------------------------------
            if t_overlap[1] == 0       # The first time
                if B[bd[1], 2] > 0     # bd[2] was once here...
                    t_overlap[1] = tt
                    Bx_max[1] = Bx_max_temp[1]
                end
            end

            if t_overlap[2] == 0
                if B[bd[2], 1] > 0     # bd[1] was once here...
                    t_overlap[2] = tt
                    Bx_max[2] = Bx_max_temp[2]
                end
            end

            if (t_fix[1] == 0) & (all(s) | !any(s))     # All-C or all-D
                t_fix[1] = tt
            end
                
            # ---------------------------   The velocity of boundaries  -------------------------------
            v[:] = bd .- bd_prev
            bd_prev .= bd
            
            # v[2] = get_v(r[bd[2]-1 < 1 ? N : bd[2]-1],  r[bd[2]])  # On the right
            # if v[2] > 0
            #     count_v_pos[2] += 1
            # end

            # v[1] = get_v(1/r[bd[1]],   1/r[bd[1]-1 < 1 ? N : bd[1]-1])  # On the left
            # if v[1] > 0
            #     count_v_pos[1] += 1
            # end
            
            # --------------  Save data for r and s  -------------
            if save_vectors & (tt in save_time)
                r_t[:, II] .= r
                s_t[:, II] .= s
                II += 1
            end
        end
        N_C[I] = sum(s)
        bd_t[I, :] .= bd
        B_x[I, 1] = B[bd[1], 1]
        B_x[I, 2] = B[bd[2], 2]
        
        r_x[I, 1] = r[bd[1]-1 < 1 ? N : bd[1]-1]
        r_x[I, 2] = r[bd[1]]
        r_x[I, 3] = r[bd[2]-1 < 1 ? N : bd[2]-1]
        r_x[I, 4] = r[bd[2]]

        B_mean[I, 1] = mean(B[Int(N/2):N, 1])
        B_mean[I, 2] = mean(B[Int(N/2):N, 2])

        # For each time, save [v_l, PC_l, PD_l, v_r, PC_r, PD_r]
        v_PC_PD_t[I, 1] = v[1]
        v_PC_PD_t[I, 4] = v[2]
        calc_PC_PD!(PC_PD, r, bd)
        v_PC_PD_t[I, 2:3] .= PC_PD[1:2]
        v_PC_PD_t[I, 5:6] .= PC_PD[3:4]

        # r_N1_t[I, 1] = r[N]
        # r_N1_t[I, 2] = r[1]

        x1_t[I] = x[1]

        I += 1
        t0 = t + 1
    end
    if save_vectors
        return N_C, bd_t, B_x, r_x, r_t, s_t, x1_t, t_overlap, Bx_max
    else
        return N_C, bd_t, B_x, r_x, t_overlap, Bx_max, v_PC_PD_t, B_mean, t_fix
    end
end

function calc_PC_PD!(PC_PD::Vector{Float64}, r::Vector{Float64}, bd::Vector{Int64})
    # Of the theory in Eqs.(5)
    # r_x is assumed same as r_{x+1} there, but actually they will be different.
    # Right boundary
    r_x = r[bd[2]]
    PC_r = 1.0 / (1.0 + exp(β*ϵ*(1.0 + 1/r_x)*c - 1/r_x))
    PD_r = 1.0 / (1.0 + exp(β*ϵ*(1.0 + 1/r_x)*(1.0 - c) - r_x))
    # Left boundary
    r_x = 1.0 / r[bd[1]]
    PC_l = 1.0 / (1.0 + exp(β*ϵ*(1.0 + 1/r_x)*c - 1/r_x))
    PD_l = 1.0 / (1.0 + exp(β*ϵ*(1.0 + 1/r_x)*(1.0 - c) - r_x))

    PC_PD[1] = PC_l
    PC_PD[2] = PD_l
    PC_PD[3] = PC_r
    PC_PD[4] = PD_r

    return nothing    
end



function get_v(r_x_1::Float64, r_x::Float64)
    v  = 1/(exp(-β*ϵ*((1 - c)/r_x-c)) + 1.0) - 1/(exp(β*ϵ*((1 - c)*(1.0 + 1/r_x_1) - r_x)) + 1.0)
    return v
end

###############################################################################################################################################
global N
global β
global ϵ
global c

function ysm_game_pbc_2dm_params(Ns::Vector{Int64}, βs::Vector{Float64}, ϵs::Vector{Float64}, cs_vec::Array{Vector{Float64}, 3}, 
                                 Ts::Array{Int64, 3}, save_vectors::Bool, c_index::Int64)
    n = 1
    nparams = length(Ns) * length(βs) * length(ϵs)
    L = length(unique(Int.(floor.(2 .^ collect(0.0:0.0005:log2(1e8)+0.0005)))))
    N_C_params = fill(-1, L, nparams)
    t_overlap_params = fill(-1, 2, nparams)
    Bx_max_params = fill(-1, 2, nparams)
    B_mean_params = fill(-1.0, L, 2, nparams)
    t_fix_params  = fill(-1, nparams)
    for Ni in eachindex(Ns)
        for βi in eachindex(βs)
            for ϵi in eachindex(ϵs)
                cs = cs_vec[Ni, βi, ϵi]
                if !isempty(cs)
                    global N = Ns[Ni]
                    global β = βs[βi]
                    global ϵ = ϵs[ϵi]
                    global c = cs[c_index]

                    T = Ts[Ni, βi, ϵi]
                    times = unique(Int.(floor.(2 .^ collect(0.0:0.0005:log2(T)+0.0005))))
                    save_time = [collect(1:10:91); times[101:100:end]]

                    s = [fill(true, Int(N/2)); fill(false, Int(N/2))]
                    r = ones(Float64, N)
                    N_C, _, _, _, t_overlap, Bx_max, _, B_mean, t_fix = update_ysm_game_pbc_2dm!(r, s, times, save_time, save_vectors)

                    N_C_params[1:length(N_C), n] .= N_C
                    t_overlap_params[:, n] .= t_overlap
                    Bx_max_params[:, n]    .= Bx_max
                    B_mean_params[1:size(B_mean, 1), :, n] .= B_mean
                    t_fix_params[n] = t_fix[1]
                end
                n += 1
            end
        end
    end
    return N_C_params, t_overlap_params, Bx_max_params, B_mean_params, t_fix_params
end

######################################################################################################################################################

function update_strategy_binary!(s::Vector{Bool}, i::Int, i_1::Int, i1::Int, dx_i_1::Float64, dx_i1::Float64, r::Vector{Float64}, random_number::Float64)
    if dx_i1*r[i] > dx_i_1/r[i_1]
        s[i] = s[i1]
        return i1
    elseif dx_i1*r[i] < dx_i_1/r[i_1]
        s[i] = s[i_1]
        return i_1
    else
        if random_number < 0.5
            s[i] = s[i1]
            return i1
        else
            s[i] = s[i_1]
            return i_1
        end
    end
end

function update_ysm_game_infbeta_2dm!(r::Vector{Float64}, s::Vector{Bool}, times::Vector{Int64}, save_time::Vector{Int64}, save_vectors::Bool)
    N_C = fill(-1, length(times))
    if save_vectors
        r_t = zeros(Float64, N, length(save_time))
        s_t = zeros(Bool, N, length(save_time))
    end
    x1_t = fill(-1.0, length(times))
    x = ones(Float64, N)
    bd = [1; Int(N/2)]
    bd_t = zeros(Int, length(times), 2)
    rbd_t = zeros(Float64, length(times), 6)

    # B_x Sojourn times at x(t)
    B = fill(0, N, 2)
    B[bd[1], 1] = 1
    B[bd[2], 2] = 1
    B_x = zeros(Int, length(times), 2)

    # r_x = Wealth ratio at x(t)
    r_x = zeros(Float64, length(times), 4)   #  [r_{x-1}(left), r_{x}(left), r_{x-1}(right), r_{x}(right)]

    # Count v < 0 at x_1(t) and v > 0 at x_2(t)
    count_v_pos = zeros(Int64, 2)   # {For boundary 1(left) and 2(right)}

    # v(t) at boundary positions
    v_t = zeros(Float64, length(times), 2)
    v = zeros(Float64, 2)

    # F = get_F()

    rand_nums = rand(N)
    rand_ids = collect(1:N)
    t0 = 1
    I = 1
    II = 1
    @inbounds for t = times
        @inbounds for tt = t0:t
            # ---------------------------------- {t → t+1} --------------------------------------- #
            # update_x!(x, s, r)
            x .= 1.0
            rand!(rand_nums)
            randperm!(rand_ids)
            for j = eachindex(s)
                i = rand_ids[j]
                si = s[i]
                i_1 = get_left(i);  i_2 = get_left(i_1);
                i1  = get_right(i); i2  = get_right(i1);

                _, dx_i_1  = update_x_pair!(x, r, s, i_2, i_1)
                dx_i_1a, _ = update_x_pair!(x, r, s, i_1, i )
                _, dx_i1   = update_x_pair!(x, r, s, i,   i1)
                dx_i1a, _  = update_x_pair!(x, r, s, i1,  i2)

                i_t = update_strategy_binary!(s, i, i_1, i1, dx_i_1+dx_i_1a, dx_i1+dx_i1a, r, rand_nums[j])
                if si != s[i]
                    if (i == i_t+1) | ((i == 1) & (i_t == N))
                        if !s[i]
                            bd[1] = i+1
                            if i == N
                                bd[1] = 1
                            end
                        else
                            bd[2] = i
                        end
                    elseif (i+1 == i_t) | ((i == N) & (i_t == 1))
                        if s[i]
                            bd[1] = i
                        else
                            bd[2] = i-1

                            if i == 1
                                bd[2] = N
                            end
                        end
                    end
                end
            end
            update_r!(r, x)
            B[bd[1], 1] += 1
            B[bd[2], 2] += 1
            v[2] = get_v(r[bd[2]-1 < 1 ? N : bd[2]-1],  r[bd[2]])  # On the right
            if v[2] > 0
                count_v_pos[2] += 1
            end

            v[1] = get_v(1/r[bd[1]],   1/r[bd[1]-1 < 1 ? N : bd[1]-1])  # On the left
            if v[1] > 0
                count_v_pos[1] += 1
            end

            # ---------------------------------------------------------------------------------------- #
            if save_vectors & (tt in save_time)
                r_t[:, II] .= r
                s_t[:, II] .= s
                II += 1
            end
        end
        N_C[I] = sum(s)
        bd_t[I, :] .= bd
        B_x[I, 1] = B[bd[1], 1]
        B_x[I, 2] = B[bd[2], 2]
        
        r_x[I, 1] = r[bd[1]-1 < 1 ? N : bd[1]-1]
        r_x[I, 2] = r[bd[1]]
        r_x[I, 3] = r[bd[2]-1 < 1 ? N : bd[2]-1]
        r_x[I, 4] = r[bd[2]]

        v_t[I, :] .= v
        x1_t[I] = x[1]

        I += 1
        t0 = t + 1
    end
    if save_vectors
        return N_C, bd_t, B_x, r_x, r_t, s_t, v_t, count_v_pos, x1_t
    else
        return N_C, bd_t, B_x, r_x, v_t, count_v_pos
    end
end



# Velocity of boundary is (+1, 0, -1). Corresponds to the case β → ∞.
function update_ysm_pbc_binary!(r::Vector{Float64}, s::Vector{Bool}, times::Vector{Int64}, save_time::Vector{Int64}, save_vectors::Bool)
    N_C = fill(-1, length(times))
    if save_vectors
        r_t = zeros(Float64, N, length(save_time))
        s_t = zeros(Bool, N, length(save_time))
    end
    x = ones(Float64, N)
    idx = [N-1; N; collect(1:N); 1; 2]
    rand_nums = rand(N)
    rand_ids = collect(1:N)
    t0 = 1
    I = 1
    II = 1
    @inbounds for t = times
        @inbounds for tt = t0:t
            # ---------------------------------- {t → t+1} --------------------------------------- #
            # update_x!(x, s, r)
            x .= 1.0
            rand!(rand_nums)
            randperm!(rand_ids)
            for j = eachindex(s)
                i = rand_ids[j]
                i_1 = get_left(i);  i_2 = get_left(i_1);
                i1  = get_right(i); i2  = get_right(i1);

                _, dx_i_1  = update_x_pair!(x, r, s, i_2, i_1)
                dx_i_1a, _ = update_x_pair!(x, r, s, i_1, i)
                _, dx_i1   = update_x_pair!(x, r, s, i,   i1)
                dx_i1a, _  = update_x_pair!(x, r, s, i1,  i2)

                # update_strategy!(s, i, i_1, i1, x, r, rand_nums[j])
                _ = update_strategy_binary!(s, i, i_1, i1, dx_i_1+dx_i_1a, dx_i1+dx_i1a, r, rand_nums[j])
            end
            update_r!(r, x)
            # ---------------------------------------------------------------------------------------- #
            if save_vectors & (tt in save_time)
                r_t[:, II] .= r
                s_t[:, II] .= s
                II += 1
            end
        end
        N_C[I] = sum(s)
        I += 1
        t0 = t + 1
    end
    if save_vectors
        return N_C, r_t, s_t
    else
        return N_C
    end
end




get_left_FB(i::Int)  = (i == 1) ? 0 : i-1         # Fixed boundary get_left (0 if outside edge)

get_right_FB(i::Int) = (i == (N+4)) ? 0 : i+1     # Fixed boundary get_right (0 if outside edge)

function update_r_FBC!(r::Vector{Float64}, x::Vector{Float64})
    for i = 3:N+1
        r[i] *= (x[i+1]/x[i])
    end
    return nothing
end

function update_ysm_game_Fixed_BC!(r::Vector{Float64}, s::Vector{Bool}, times::Vector{Int64}, save_time::Vector{Int64}, save_vectors::Bool)
    ### Initial condition => ....CCCCDDDD....
    r = [1.0; 1.0; r; 1.0; 1.0];
    s = [true; true; s; false; false]
    N_C = fill(-1, length(times))
    if save_vectors
        r_t = fill(-1.0,  N, length(save_time))
        s_t = fill(false, N, length(save_time))
    end
    x = ones(Float64, N+4)
    bd = [Int(N/2)+2]
    is_finish = false

    # B_x Sojourn times at x(t)
    B = fill(0, N+4)
    B[bd[1]] = 1
    B_x = zeros(Int, length(times))

    # r_x = Wealth ratio at x(t)
    r_x = zeros(Float64, length(times), 2)   #  [r_{x-1}, r_{x}]

    # F = get_F()

    # nbs_left = zeros(Int, 2)        # i-2, i-1
    # nbs_right = zeros(Int, 2)       # i+1, i+2
    dx_temp = zeros(Float64, 2)     # For i-1 and i+1
    # bd = [1; Int(N/2)]
    bd_t = fill(-1, length(times))
    # rbd_t = zeros(Float64, length(times), 6)
    rand_nums = rand(N+4)
    rand_ids = collect(1:N+4)
    t0 = 1
    I = 1
    II = 1
    @inbounds for t = times
        @inbounds for tt = t0:t
            # ---------------------------------- {t → t+1} --------------------------------------- #
            # update_x!(x, s, r)
            x .= 1.0
            rand!(rand_nums)
            randperm!(rand_ids)
            for j = eachindex(s)
                i = rand_ids[j]
                si = s[i]
                i_1 = get_left_FB(i);  
                i_2 = get_left_FB(i_1);
                i1  = get_right_FB(i); 
                i2  = get_right_FB(i1);

                ### Play games 
                dx_temp .= 0.0
                if (i_2 > 0) & (i_1 > 0)
                    _, dx_i_1 = update_x_pair!(x, r, s, i_2, i_1)
                    dx_temp[1] += dx_i_1
                end
                if i_1 > 0
                    dx_i_1, _ = update_x_pair!(x, r, s, i_1, i)
                    dx_temp[1] += dx_i_1
                end
                if (i2 > 0) & (i1 > 0)
                    dx_i1, _ = update_x_pair!(x, r, s, i1, i2)
                    dx_temp[2] += dx_i1
                end
                if i1 > 0
                    _, dx_i1 = update_x_pair!(x, r, s, i, i1)
                    dx_temp[2] += dx_i1
                end

                ### Update strategy of i site
                if (i > 2) & (i < N+3)
                    _ = update_strategy!(s, i, i_1, i1, dx_temp[1], dx_temp[2], r, rand_nums[j])
                end

                ### Track the boundary position
                if si != s[i]
                    if s[i]     # It is now C (previously D)
                        bd[1] += 1
                    else        # It is now D (previously C)
                        bd[1] -= 1
                    end
                end

                ### End simulation if one strategy dominates
                if (bd[1] < 3) | (bd[1] >= N+2)
                    if save_vectors
                        return N_C, bd_t, r_t, s_t
                    else
                        return N_C, bd_t
                    end
                end
            end
            update_r_FBC!(r, x)
            r[1] = r[2] = 1.0
            r[N+2] = r[N+3] = r[N+4] = 1.0
            B[bd[1]] += 1

            # ---------------------------------------------------------------------------------------- #
            if save_vectors & (tt in save_time)
                r_t[:, II] .= r[3:N+2]
                s_t[:, II] .= s[3:N+2]
                II += 1
            end
        end
        N_C[I]  = sum(s) - 2
        bd_t[I] = bd[1] - 2

        B_x[I, 1] = B[bd[1]]
        r_x[I, 1] = r[bd[1]-1 < 1 ? N : bd[1]-1]
        r_x[I, 2] = r[bd[1]]

        I += 1
        t0 = t + 1
    end
    if save_vectors
        return N_C, bd_t, B_x, r_x, r_t, s_t
    else
        return N_C, bd_t, B_x, r_x
    end
end



#############################  Wealth-independent PD game  ############################

P_L_PD_game(payoff_i_1::Float64, payoff_i1::Float64) = 1.0 / (1.0 + exp(β*(payoff_i1 - payoff_i_1)))  # The probability to copy left (i-1) neighbor.

function update_strategy_PD_game!(s::Vector{Bool}, i::Int, i_1::Int, i1::Int, payoff_i_1::Float64, payoff_i1::Float64, random_number::Float64)
    if random_number < P_L_PD_game(payoff_i_1, payoff_i1)
        s[i] = s[i_1]
        return i_1
    else
        s[i] = s[i1]
        return i1
    end
end

function update_PD_game_pbc!(s::Vector{Bool}, times::Vector{Int64}, save_time::Vector{Int64})
    N_C = fill(-1, length(times))
    rand_nums = rand(N)
    rand_ids = collect(1:N)
    if save_vectors
        s_t = fill(false, N, length(save_time))
    end
    t0 = 1
    I = 1
    II = 1
    @inbounds for t = times
        @inbounds for tt = t0:t
            # ---------------------------------- {t → t+1} --------------------------------------- #
            rand!(rand_nums)
            randperm!(rand_ids)
            for j = eachindex(s)
                i = rand_ids[j]

                i_1 = get_left(i);  i_2 = get_left(i_1);
                i1  = get_right(i); i2  = get_right(i1);

                _, payoff_i_1 = get_f(s, i_2, i_1)
                payoff_i_1a,_ = get_f(s, i_1, i)
                _, payoff_i1  = get_f(s, i,   i1)
                payoff_i1a, _ = get_f(s, i1,  i2)

                _ = update_strategy_PD_game!(s, i, i_1, i1, payoff_i_1 + payoff_i_1a, payoff_i1 + payoff_i1a, rand_nums[j])
            end
            # ---------------------------------------------------------------------------------------- #
            if save_vectors & (tt in save_time)
                s_t[:, II] .= s
                II += 1
            end
        end
        N_C[I] = sum(s)
        I += 1
        t0 = t + 1
    end
    if save_vectors
        return N_C, s_t
    else
        return N_C
    end
end


function update_PD_game_fbc!(s::Vector{Bool}, times::Vector{Int64})
    N_C = fill(-1, length(times))
    rand_nums = rand(N)
    rand_ids = collect(1:N)
    t0 = 1
    I = 1
    II = 1
    @inbounds for t = times
        @inbounds for tt = t0:t
            # ---------------------------------- {t → t+1} --------------------------------------- #
            rand!(rand_nums)
            randperm!(rand_ids)
            for j = eachindex(s)
                i = rand_ids[j]

                i_1 = i-1 < 1 ? 2   : i-1
                i_2 = i-2 < 1 ? 4-i : i-2
                i1  = i+1 > N ? N-1 : i+1
                i2  = i+2 > N ? 2N-2-i : i+2

                _, payoff_i_1 = get_f(s, i_2, i_1)
                payoff_i_1a,_ = get_f(s, i_1, i)
                _, payoff_i1  = get_f(s, i,   i1)
                payoff_i1a, _ = get_f(s, i1,  i2)

                _ = update_strategy_PD_game!(s, i, i_1, i1, payoff_i_1 + payoff_i_1a, payoff_i1 + payoff_i1a, rand_nums[j])
            end
            # ---------------------------------------------------------------------------------------- #
        end
        N_C[I] = sum(s)
        I += 1
        t0 = t + 1
    end
    return N_C
end