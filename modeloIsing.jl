using BenchmarkTools, StaticArrays
using Random: default_rng, seed!

module MC
    struct JModel
        connected_sites::Array{Int32,2}
        coord_num::Int8
    end

    # Calcula a soma dos vizinhos (h)
    compute_effective_field(s, ispin, jmodel) =
        sum((s[jmodel.connected_sites[j, ispin]] for j in 1:jmodel.coord_num))

    # O Algoritmo de Heat Bath
    function ising_update!(jmodel, s, β, niters, max_h, rng)
        num_spins = length(s)
        min_h = -max_h
        prob = [1/(1+exp(-2*β*h)) for h in min_h:max_h]
        h = 0
        for iter in 1:niters
            for ispin in 1:num_spins 
                h = compute_effective_field(s, ispin, jmodel)
                s[ispin] = ifelse(rand(rng) < prob[h-min_h+1], +1, -1)
            end
        end
    end
end


#EXERCICIO 2: NNN
function nnn_model_2D(L)
   
    sites = Array{Int32,2}(undef, 8, L^2)
    to_site_idx(i,j) = mod1(i, L) + L*(mod1(j, L)-1)
    
    disp = [
        [-1, 0], [1, 0], [0, -1], [0, 1],
        [-1, -1], [-1, 1], [1, -1], [1, 1]
    ]
    
    for j in 1:L, i in 1:L
        isite = to_site_idx(i, j)
        for d in 1:8
           sites[d, isite] = to_site_idx(i+disp[d][1], j+disp[d][2])
        end
    end
    
    return MC.JModel(sites, Int8(8))
end


L = 100
num_spins = L^2
const β_crit = log(1+sqrt(2))/2

rand_ising2d(m, n=m) = rand(Int8[-1, 1], m, n)
s₀ = rand_ising2d(100)

model_nnn = nnn_model_2D(L)
s = copy(vcat(s₀...))

seed!(4649)
rng = default_rng()

display(@benchmark MC.ising_update!(model_nnn, s, β_crit, 10^3, 8, rng))