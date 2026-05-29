
# ε < 1/8 for Random Initial Condition
# ε < 1/4 for 2-domain Initial Condition (...CCCDDD...)
using Distributed
using ClusterManagers
n_nodes = 2
cpus_per_node = 50		# Maximum cpus==60
num_procs = n_nodes * cpus_per_node
param_index = parse(Int, split(split(split(PROGRAM_FILE, "/")[end], ".")[1], "_")[end])
# addprocs(num_procs)
# addprocs_slurm("supersting85", ntasks = n_nodes, cpus_per_task = cpus_per_node)
addprocs_slurm(num_procs, nodes = n_nodes)
@everywhere using Dates
@everywhere using StatsBase
@everywhere using Random
@everywhere using DelimitedFiles
@everywhere filepath = pwd() * "/"
@everywhere include(filepath * "functions_game_e.jl")
@everywhere cs = collect(0.61:0.02:0.79)
# @everywhere cs = 1 .+ (0.99-1)/log10(1e-2)*log10.(LinRange(1e-2, 1, 20))
# @everywhere cs = [0.67; 0.69; 0.70; 0.71]
@everywhere const c = cs[$(param_index)]
@everywhere const N = Int(4000)
@everywhere const β = 100.0
@everywhere const ϵ = 0.01
@everywhere const p = 0.0
@everywhere T = Int(1e6)
@everywhere r = ones(Float64, N)

### Times 
@everywhere times = unique(Int.(floor.(2 .^ collect(0.0:0.0005:log2(T)+0.0005))))
@everywhere save_time = [collect(1:10:91); times[101:100:end]]

# @everywhere times = collect(1:T+1)
# @everywhere save_time = [collect(1:100:10001); collect(10001+1000:1000:T+1)]
# @everywhere save_time = unique([collect(1:100:10001); collect(10001:1000:Int(1e5)+1); collect(Int(1e5)+1:10000:T+1)])
# @everywhere save_time = times[1:10:end]

@everywhere save_vectors = false
@everywhere is_2dm 	     = true		# Periodic BC (initial condition is ....CCCCDDDD....)
@everywhere is_fbc       = false    # Fixed BC
@everywhere init_random  = false
@everywhere if is_fbc == true @assert is_2dm == false end
@everywhere if is_2dm == true @assert is_fbc == false end
@everywhere if is_2dm == true @assert init_random == false end
@everywhere if is_fbc == true @assert init_random == false end
@everywhere if isinf(β) is_infbeta = true else is_infbeta = false end

### Initial condition of strategies
if init_random
	### ....CDDCDCCD....
	@everywhere s = [rand([true, false]) for i = 1:N]
else
	### ....CCCCDDDD....
	@everywhere s = [fill(true, Int(N/2)); fill(false, Int(N/2))]
end

Future_w = [Future(i) for i in workers()]
t₀ = now()
for (i,j) in enumerate(workers())
    Future_w[i] = @spawnat j begin
		if is_fbc
			output = update_ysm_game_Fixed_BC!(r, s, times, save_time, save_vectors)
		else
			if is_2dm
				if is_infbeta
					output = update_ysm_game_infbeta_2dm!(r, s, times, save_time, save_vectors)
				else
					output = update_ysm_game_pbc_2dm!(r, s, times, save_time, save_vectors)  ## <=====================
				end
			else
				output = update_ysm_game_pbc!(r, s, times, save_time, save_vectors)			
			end
		end
		return output
    end
    println("Process loaded! : Worker ", i)
end

NC_all = zeros(Int, length(times), nworkers())
if save_vectors
	rt_all = zeros(N, length(save_time) , nworkers())
	st_all = zeros(N, length(save_time) , nworkers())
	x1t_all = zeros(length(times), nworkers())
end

if is_2dm
	# bd_all = zeros(Int, length(times), 2, nworkers())
	# B_x_all = zeros(Int, length(times), 2, nworkers())
	r_x_all = zeros(Float64, length(times), 4, nworkers())
	# v_t_all = zeros(Float64, length(times), 2, nworkers())
	# n_v_pos = zeros(Int, 2, nworkers())
	# t_overlap_all = zeros(Int, 2, nworkers())
	# Bx_max_all = zeros(Int, 2, nworkers())
	# v_PC_PD_all = zeros(Float64, length(times), 6, nworkers())
	B_mean_all = zeros(Float64, length(times), 2, nworkers())
	t_fix_all = zeros(Int, nworkers())
end

if is_fbc
	bd_all = zeros(Int, length(times), nworkers())
	B_x_all = zeros(Int, length(times), nworkers())
	r_x_all = zeros(Float64, length(times), 2, nworkers())
end

filename = filepath * "pbc_2dm_eps_$(ϵ)_beta_$(β)_(N$N)/$(param_index)/"
# filename = filepath * "pbc_nrec_p_$(p)_eps_$(ϵ)_beta_$(β)_(N$N)/$(param_index)/"
# filename = filepath * "pbc_beta_$(β)_eps_$(ϵ)_(N$N)/$(param_index)/"
# filename = filepath * "pbc_randominit_eps_$(ϵ)_beta_$(β)_(N$N)/$(param_index)/"
mkpath(filename)

for (i,j) in enumerate(workers())
	output = fetch(Future_w[i])
	if save_vectors
		if is_fbc
			N_C, bd_t, B_x, r_x, r_t, s_t = output
			bd_all[:, i] .= bd_t
			B_x_all[:, i] .= B_x
			r_x_all[:, :, i] .= r_x
		else
			if !is_2dm
				N_C, r_t, s_t = output
			else
				# N_C, bd_t, B_x, r_x, r_t, s_t, x1t, t_overlap, Bx_max = output
				# bd_all[:, :, i] .= bd_t
				# B_x_all[:, :, i] .= B_x
				# r_x_all[:, :, i] .= r_x
				# t_overlap_all[:, i] .= t_overlap
				# Bx_max_all[:, i] .= Bx_max
				# v_t_all[:, :, i] .= v_t
				# n_v_pos[:, i] .= n_v
				
			end	
		end
		NC_all[:, i] .= N_C
		# rt_all[:, :, i] .= r_t
		# st_all[:, :, i] .= s_t
		# x1t_all[:, i] .= x1t
	else
		if is_fbc
			N_C, bd_t, B_x, r_x = output
			bd_all[:, i] .= bd_t
			B_x_all[:, i] .= B_x
			r_x_all[:, :, i] .= r_x
		else
			if !is_2dm
				N_C = output
			else
				## N_C, bd_t, B_x, r_x, t_overlap, Bx_max, v_PC_PD_t, B_mean, t_fix
				N_C, _, _, r_x, _, _, _, B_mean, t_fix = output
				# bd_all[:, :, i] .= bd_t
				# B_x_all[:, :, i] .= B_x
				r_x_all[:, :, i] .= r_x
				# t_overlap_all[:, i] .= t_overlap
				# Bx_max_all[:, i] .= Bx_max
				# v_PC_PD_all[:, :, i] .= v_PC_PD_t
				# v_t_all[:, :, i] .= v_t
				# n_v_pos[:, i] .= n_v
				B_mean_all[:, :, i] .= B_mean
				t_fix_all[i] = t_fix[1]
			end
		end
		NC_all[:, i] .= N_C
	end
    rmprocs(j)
	println("Process finished! : worker $j")
end

println("Finished! ($(now()-t₀))")

writedlm(filename * "N_C.csv",NC_all, ',')

if save_vectors
	writedlm(filename * "rt.csv", rt_all, ',')
	writedlm(filename * "st.csv", st_all, ',')
	writedlm(filename * "x1t.csv", x1t_all, ',')
end

if is_2dm | is_fbc
	# writedlm(filename * "bd_t.csv", bd_all, ',')
	# writedlm(filename * "B_x.csv", B_x_all, ',')
	# writedlm(filename * "t_overlap.csv", t_overlap_all, ',')
	# writedlm(filename * "Bx_max.csv", Bx_max_all, ',')
	# writedlm(filename * "v_PC_PD_t.csv", v_PC_PD_all, ',')
	writedlm(filename * "r_x.csv", r_x_all, ',')
	writedlm(filename * "B_mean.csv", B_mean_all, ',')
	writedlm(filename * "t_fix.csv", t_fix_all, ',')
end

# if is_2dm
	# writedlm(filename * "vt.csv", v_t_all, ',')
	# writedlm(filename * "n_v_pos.csv", n_v_pos, ',')
# end