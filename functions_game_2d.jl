function get_f(s::Matrix{Bool}, ind1::Int, ind2::Int)    # Payoffs of i and j
    f_ind1 = 0.0
    f_ind2 = 0.0
    if s[ind2]
        f_ind1 += 1.0
        f_ind2 -= c
    end
    if s[ind1]
        f_ind1 -= c
        f_ind2 += 1.0
    end
    return ϵ*f_ind1, ϵ*f_ind2
end

function update_x_pair!(x::Matrix{Float64}, r::Matrix{Vector{Float64}}, s::Matrix{Bool}, ind1::Int, ind2::Int, ax::Int)    # i < j (neighbor on the 'right')
    ### ax == 1: column axis,     ax == 2: row axis
    ### r[i] == w[j]/w[i] == w[i+1]/w[i]
    ### x[i] == w[i](t+1)/w[i](t) ??
    m = min(1.0, r[ind1][ax])      # Used the fact  m/r[i] == min(1.0, 1/r[i])
    pf_1, pf_2 = get_f(s, ind1, ind2)
    dx_1 = pf_1 * m
    dx_2 = pf_2 * m/r[ind1][ax]
    x[ind1] += dx_1
    x[ind2] += dx_2
    return dx_1, dx_2
end

coord2ind(i::Int, j::Int) = (j-1)*N + i   # i is column, j is row.

function update_r!(r::Matrix{Vector{Float64}}, x::Matrix{Float64})
    for j = 1:N-1
        for i = 1:N-1
            r[i,j][1] *= (x[i+1, j]/x[i,j])
            r[i,j][2] *= (x[i, j+1]/x[i,j])
        end
    end
    ### j = N
    for i = 1:N-1
        r[i,N][1] *= (x[i+1, N]/x[i,N])
        r[i,N][2] *= (x[i,   1]/x[i,N])
    end
    ### i = N
    for j = 1:N-1
        r[N,j][1] *= (x[1,   j]/x[N,j])
        r[N,j][2] *= (x[N, j+1]/x[N,j])
    end
    # i = N, j = N
    r[N,N][1] *= (x[1, N]/x[N,N])
    r[N,N][2] *= (x[N, 1]/x[N,N])
    return nothing
end

# Probability to copy 'left' neighbor
# P_L(r_i_1::Float64, r_i::Float64, dx_i_1::Float64, dx_i1::Float64) = 1.0 / (1.0 + exp(β*(dx_i1*r_i - dx_i_1/r_i_1)))
function Probs_WPD!(P::Vector{Float64}, r::Matrix{Vector{Float64}}, ind::Int, down::Int, left::Int, dx_temp::Vector{Float64})
    p_down  = exp(β*(dx_temp[1] / r[down][1]))
    p_up    = exp(β*(dx_temp[2] * r[ind][1]))
    p_left  = exp(β*(dx_temp[3] / r[left][2]))
    p_right = exp(β*(dx_temp[4] * r[ind][2]))
    p_0 = p_up + p_down + p_left + p_right
    P[1] = p_down  / p_0
    P[2] = p_up    / p_0
    P[3] = p_left  / p_0
    P[4] = p_right / p_0
end

function update_strategy!(s::Matrix{Bool}, P::Vector{Float64}, r::Matrix{Vector{Float64}}, ind::Int, ind_nbs::Vector{Int}, dx_temp::Vector{Float64}, rand_num::Float64, Probs!::Function)
    Probs!(P, r, ind, ind_nbs[1], ind_nbs[3], dx_temp)
    if rand_num < P[1]
        s[ind] = s[ind_nbs[1]]
        return ind_nbs[1]
    elseif rand_num < P[1]+P[2]
        s[ind] = s[ind_nbs[2]]
        return ind_nbs[2]
    elseif rand_num < P[1]+P[2]+P[3]
        s[ind] = s[ind_nbs[3]]
        return ind_nbs[3]
    else
        s[ind] = s[ind_nbs[4]]
        return ind_nbs[4]
    end
end

get_prev(j::Int) = j-1 < 1 ? N : j-1
get_next(j::Int) = j+1 > N ? 1 : j+1

function ind2coord(ind::Int)
    a = mod(ind, N)
    a = a == 0 ? N : a
    return a, div(ind-a+N, N)
end

function get_neighbors!(ind_nbs::Vector{Int}, ind::Int)
    i, j = ind2coord(ind)
    ind_nbs[1] = coord2ind(get_prev(i), j)  # down
    ind_nbs[2] = coord2ind(get_next(i), j)  # up
    ind_nbs[3] = coord2ind(i, get_prev(j))  # left
    ind_nbs[4] = coord2ind(i, get_next(j))  # right
    return nothing
end

function update_ysm_game_pbc_2d!(r::Matrix{Vector{Float64}}, s::Matrix{Bool}, times::Vector{Int64}, save_time::Vector{Int64}, save_vectors::Bool)
    N_C = fill(-1, length(times))
    if save_vectors
        r_t = zeros(Float64, N^2 * 2, length(save_time))
        s_t = zeros(Bool,    N^2, length(save_time))
        x_t = zeros(Float64, length(times))     # Real x[1,1] values 
    end
    P = zeros(Float64, 4)
    ind_nbs = zeros(Int64, 4)
    ind_nbs_nbs = zeros(Int64, 4)
    dx_temp = zeros(Float64, 4)

    t_fix = zeros(Int, 1)

    x = fill(1.0, N, N)
    rand_nums = rand(N^2)
    rand_ids = collect(1:N^2)
    t0 = 1
    I = 1
    II = 1
    @inbounds for t = times
        @inbounds for tt = t0:t
            # ---------------------------------- {t → t+1} --------------------------------------- #
            x .= 1.0
            rand!(rand_nums)
            randperm!(rand_ids)
            for it = eachindex(rand_ids)
                ind = rand_ids[it]  # ind: Choosen for death
                get_neighbors!(ind_nbs, ind)
                for (k, ind_nb) in enumerate(ind_nbs)
                    get_neighbors!(ind_nbs_nbs, ind_nb)
                    _, dx_a = update_x_pair!(x, r, s, ind_nbs_nbs[1], ind_nb, 1)
                    dx_b, _ = update_x_pair!(x, r, s, ind_nb, ind_nbs_nbs[2], 1)
                    _, dx_c = update_x_pair!(x, r, s, ind_nbs_nbs[3], ind_nb, 2)
                    dx_d, _ = update_x_pair!(x, r, s, ind_nb, ind_nbs_nbs[4], 2)
                    dx_temp[k] = dx_a + dx_b + dx_c + dx_d
                end
                _ = update_strategy!(s, P, r, ind, ind_nbs, dx_temp, rand_nums[it], Probs_WPD!)
            end
            update_r!(r, x)
            # ---------------------------------------------------------------------------------------- #
            if save_vectors & (tt in save_time)
                r_t[:, II] .= reduce(vcat, r)
                s_t[:, II] .= reduce(vcat, s)
                II += 1
            end

            if (t_fix[1] == 0) & (all(s) | !any(s))
                t_fix[1] = tt
            end 
        end
        N_C[I] = sum(s)
        if save_vectors
            x_t[I] = x[1,1]
        end
        I += 1
        t0 = t + 1
    end
    if save_vectors
        return N_C, r_t, s_t, x_t, t_fix
    else
        return N_C, t_fix
    end
end

##############################################################################################################################################
# global N
# global β
# global ϵ
# global c

# function ysm_game_pbc_2d_params(Ns::Vector{Int64}, βs::Vector{Float64}, ϵs::Vector{Float64}, cs_vec::Array{Vector{Float64}, 3}, 
#                                  Ts::Array{Int64, 3}, c_index::Int64)
#     n = 1
#     nparams = length(Ns) * length(βs) * length(ϵs)
#     L = length(unique(Int.(floor.(2 .^ collect(0.0:0.0005:log2(1e6)+0.0005)))))
#     N_C_params = fill(-1, L, nparams)
#     t_fix_params  = fill(0, nparams)
    
#     for Ni in eachindex(Ns)
#         for βi in eachindex(βs)
#             for ϵi in eachindex(ϵs)
#                 cs = cs_vec[Ni, βi, ϵi]
#                 if !isempty(cs)
#                     global N = Ns[Ni]
#                     global β = βs[βi]
#                     global ϵ = ϵs[ϵi]
#                     global c = cs[c_index]

#                     T = Ts[Ni, βi, ϵi]
#                     times = unique(Int.(floor.(2 .^ collect(0.0:0.0005:log2(T)+0.0005))))
#                     save_time = [collect(1:10:91); times[101:100:end]]

#                     s = fill(false, N, N)
# 	                s[1:Int(round(N/√2)), 1:Int(round(N/√2))] .= true
#                     s = circshift(s, (Int(round(N/2-N/(2√2))), Int(round(N/2-N/(2√2)))))

#                     r = reshape([[1.0, 1.0] for _ = 1:N^2], N, N)
#                     N_C, t_fix = update_ysm_game_pbc_2d!(r, s, times, save_time, false)

#                     N_C_params[1:length(N_C), n] .= N_C
#                     t_fix_params[n] = t_fix[1]
#                 end
#                 n += 1
#             end
#         end
#     end
#     return N_C_params, t_fix_params
# end



##############################################################################################################
### Update x according to the conventional PD game
function get_payoffs_PD(s::Matrix{Bool}, ind1::Int, ind2::Int)    # i < j (neighbor on the 'right')
    ### ax == 1: column axis,     ax == 2: row axis
    pf_1, pf_2 = get_f(s, ind1, ind2)
    return pf_1, pf_2
end

function Probs_PD!(P::Vector{Float64}, r::Matrix{Vector{Float64}}, ind::Int, up::Int, left::Int, pf_temp::Vector{Float64})
    p_down  = exp(β*(pf_temp[1]))
    p_up    = exp(β*(pf_temp[2]))
    p_left  = exp(β*(pf_temp[3]))
    p_right = exp(β*(pf_temp[4]))
    p_0 = p_up + p_down + p_left + p_right
    P[1] = p_down  / p_0
    P[2] = p_up    / p_0
    P[3] = p_left  / p_0
    P[4] = p_right / p_0
end

### Conventional PD game on a 2D lattice
function update_ysm_game_pbc_2d_PD!(r::Matrix{Vector{Float64}}, s::Matrix{Bool}, times::Vector{Int64}, save_time::Vector{Int64}, save_vectors::Bool)
    N_C = fill(-1, length(times))
    if save_vectors
        r_t = zeros(Float64, N^2 * 2, length(save_time))
        s_t = zeros(Bool,    N^2,     length(save_time))
    end
    P           = zeros(Float64, 4)
    ind_nbs     = zeros(Int64, 4)
    ind_nbs_nbs = zeros(Int64, 4)
    pf_temp     = zeros(Float64, 4)

    rand_nums = rand(N^2)
    rand_ids  = collect(1:N^2)
    t0 = 1
    I = 1
    II = 1
    @inbounds for t = times
        @inbounds for tt = t0:t
            # ---------------------------------- {t → t+1} --------------------------------------- #
            rand!(rand_nums)
            randperm!(rand_ids)
            for it = eachindex(rand_ids)
                ind = rand_ids[it]  # ind: Choosen for death
                get_neighbors!(ind_nbs, ind)
                for (k, ind_nb) in enumerate(ind_nbs)
                    get_neighbors!(ind_nbs_nbs, ind_nb)
                    _, pf_a = get_payoffs_PD(s, ind_nbs_nbs[1], ind_nb)
                    pf_b, _ = get_payoffs_PD(s, ind_nb, ind_nbs_nbs[2])
                    _, pf_c = get_payoffs_PD(s, ind_nbs_nbs[3], ind_nb)
                    pf_d, _ = get_payoffs_PD(s, ind_nb, ind_nbs_nbs[4])
                    pf_temp[k] = pf_a + pf_b + pf_c + pf_d
                end
                _ = update_strategy!(s, P, r, ind, ind_nbs, pf_temp, rand_nums[it], Probs_PD!)
            end
            # ---------------------------------------------------------------------------------------- #
            if save_vectors & (tt in save_time)
                r_t[:, II] .= reduce(vcat, r)
                s_t[:, II] .= reduce(vcat, s)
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

### Conventional PD game with β → ∞
function update_ysm_game_pbc_2d_PD_infbeta!(r::Matrix{Vector{Float64}}, s::Matrix{Bool}, times::Vector{Int64}, save_time::Vector{Int64}, save_vectors::Bool)
    N_C = fill(-1, length(times))
    if save_vectors
        r_t = zeros(Float64, N^2 * 2, length(save_time))
        s_t = zeros(Bool,    N^2,     length(save_time))
    end
    P           = zeros(Float64, 4)
    ind_nbs     = zeros(Int64, 4)
    ind_nbs_nbs = zeros(Int64, 4)
    pf_temp     = zeros(Float64, 4)

    rand_nums = rand(N^2)
    rand_ids  = collect(1:N^2)
    t0 = 1
    I = 1
    II = 1
    @inbounds for t = times
        @inbounds for tt = t0:t
            # ---------------------------------- {t → t+1} --------------------------------------- #
            randperm!(rand_ids)
            for it = eachindex(rand_ids)
                ind = rand_ids[it]  # ind: Choosen for death
                get_neighbors!(ind_nbs, ind)
                for (k, ind_nb) in enumerate(ind_nbs)
                    get_neighbors!(ind_nbs_nbs, ind_nb)
                    _, pf_a = get_payoffs_PD(s, ind_nbs_nbs[1], ind_nb)
                    pf_b, _ = get_payoffs_PD(s, ind_nb, ind_nbs_nbs[2])
                    _, pf_c = get_payoffs_PD(s, ind_nbs_nbs[3], ind_nb)
                    pf_d, _ = get_payoffs_PD(s, ind_nb, ind_nbs_nbs[4])
                    pf_temp[k] = pf_a + pf_b + pf_c + pf_d
                end
                update_strategy_infbeta!(s, ind, ind_nbs, pf_temp)
            end
            # ---------------------------------------------------------------------------------------- #
            if save_vectors & (tt in save_time)
                r_t[:, II] .= reduce(vcat, r)
                s_t[:, II] .= reduce(vcat, s)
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

function update_strategy_infbeta!(s::Matrix{Bool}, ind::Int, ind_nbs::Vector{Int}, dx_temp::Vector{Float64})
    s[ind] = s[ind_nbs[argmax(dx_temp)]]
    return nothing
end

################################################################################################################
## Update in random sequence (not shuffle)
function update_ysm_game_pbc_PD_seq!(r::Matrix{Vector{Float64}}, s::Matrix{Bool}, times::Vector{Int64}, save_time::Vector{Int64}, save_vectors::Bool)
    N_C = fill(-1, length(times))
    if save_vectors
        r_t = zeros(Float64, N^2 * 2, length(save_time))
        s_t = zeros(Bool,    N^2,     length(save_time))
    end
    P           = zeros(Float64, 4)
    ind_nbs     = zeros(Int64, 4)
    ind_nbs_nbs = zeros(Int64, 4)
    pf_temp     = zeros(Float64, 4)

    t_fix = zeros(Int, 1)

    rand_nums = rand(N^2)
    rand_ids  = collect(1:N^2)
    ids = collect(1:N^2)
    t0 = 1
    I = 1
    II = 1
    @inbounds for t = times
        @inbounds for tt = t0:t
            # ---------------------------------- {t → t+1} --------------------------------------- #
            rand!(rand_nums)
            rand!(rand_ids, ids)     ############ (instead of 'randperm!')
            for it = eachindex(rand_ids)
                ind = rand_ids[it]  # ind: Choosen for death
                get_neighbors!(ind_nbs, ind)
                for (k, ind_nb) in enumerate(ind_nbs)
                    get_neighbors!(ind_nbs_nbs, ind_nb)
                    _, pf_a = get_payoffs_PD(s, ind_nbs_nbs[1], ind_nb)
                    pf_b, _ = get_payoffs_PD(s, ind_nb, ind_nbs_nbs[2])
                    _, pf_c = get_payoffs_PD(s, ind_nbs_nbs[3], ind_nb)
                    pf_d, _ = get_payoffs_PD(s, ind_nb, ind_nbs_nbs[4])
                    pf_temp[k] = pf_a + pf_b + pf_c + pf_d
                end
                
                if isinf(β)
                    update_strategy_infbeta!(s, ind, ind_nbs, pf_temp)
                else
                    _ = update_strategy!(s, P, r, ind, ind_nbs, pf_temp, rand_nums[it], Probs_PD!)
                end
            end
            # ---------------------------------------------------------------------------------------- #
            if save_vectors & (tt in save_time)
                r_t[:, II] .= reduce(vcat, r)
                s_t[:, II] .= reduce(vcat, s)
                II += 1
            end

            if (t_fix[1] == 0) & (all(s) | !any(s))
                t_fix[1] = tt
            end 
        end
        N_C[I] = sum(s)
        I += 1
        t0 = t + 1
    end
    if save_vectors
        return N_C, r_t, s_t, t_fix
    else
        return N_C, t_fix
    end
end


# global N
# global β
# global ϵ
# global c

# function ysm_game_pbc_2d_PD_seq_params(Ns::Vector{Int64}, βs::Vector{Float64}, ϵs::Vector{Float64}, cs_vec::Array{Vector{Float64}, 3}, 
#                                  Ts::Array{Int64, 3}, c_index::Int64)
#     n = 1
#     nparams = length(Ns) * length(βs) * length(ϵs)
#     L = length(unique(Int.(floor.(2 .^ collect(0.0:0.0005:log2(1e6)+0.0005)))))
#     N_C_params = fill(-1, L, nparams)
#     t_fix_params  = fill(0, nparams)
    
#     for Ni in eachindex(Ns)
#         for βi in eachindex(βs)
#             for ϵi in eachindex(ϵs)
#                 cs = cs_vec[Ni, βi, ϵi]
#                 if !isempty(cs)
#                     global N = Ns[Ni]
#                     global β = βs[βi]
#                     global ϵ = ϵs[ϵi]
#                     global c = cs[c_index]

#                     T = Ts[Ni, βi, ϵi]
#                     times = unique(Int.(floor.(2 .^ collect(0.0:0.0005:log2(T)+0.0005))))
#                     save_time = [collect(1:10:91); times[101:100:end]]

#                     s = fill(false, N, N)
# 	                s[1:Int(round(N/√2)), 1:Int(round(N/√2))] .= true
#                     s = circshift(s, (Int(round(N/2-N/(2√2))), Int(round(N/2-N/(2√2)))))

#                     r = reshape([[1.0, 1.0] for _ = 1:N^2], N, N)
#                     N_C, t_fix = update_ysm_game_pbc_PD_seq!(r, s, times, save_time, false)

#                     N_C_params[1:length(N_C), n] .= N_C
#                     t_fix_params[n] = t_fix[1]
#                 end
#                 n += 1
#             end
#         end
#     end
#     return N_C_params, t_fix_params
# end