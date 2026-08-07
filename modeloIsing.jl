using BenchmarkTools, StaticArrays
using Random: default_rng, seed!

module MC
    struct JModel
        connected_sites::Array{Int32,2}
        coord_num::Int8
    end

    # Calcula a soma dos vizinhos (campo efetivo h)
    compute_effective_field(s, ispin, jmodel) =
        sum((s[jmodel.connected_sites[j, ispin]] for j in 1:jmodel.coord_num))

    # O Algoritmo de Heat Bath (1 atualização por passo)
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

    
    # MEDIÇÕES FÍSICAS
    

    # 1. Magnetização média por spin: m = (1/N) * sum(s_i)
    compute_magnetization(s) = sum(s) / length(s)

    # 2. Energia média por spin: E = -0.5 * sum(s_i * h_i) / N
    function compute_energy(s, jmodel)
        num_spins = length(s)
        total_energy = 0.0
        for ispin in 1:num_spins
            h = compute_effective_field(s, ispin, jmodel)
            total_energy -= s[ispin] * h
        end
        # Divide por 2.0 para não contar a mesma interação duas vezes
        return (total_energy / 2.0) / num_spins
    end

    # 3. Executa a simulação e grava a evolução de M e E
    function run_simulation(jmodel, s_initial, β, niters, max_h, rng)
        s = copy(s_initial)
        
        # Vetores para armazenar a evolução ao longo do tempo
        mag_history = Float64[]
        energy_history = Float64[]
        
        # Estado inicial (passo 0)
        push!(mag_history, compute_magnetization(s))
        push!(energy_history, compute_energy(s, jmodel))

        # Loop de passos Monte Carlo
        for iter in 1:niters
            ising_update!(jmodel, s, β, 1, max_h, rng)
            
            # Medição no passo atual
            push!(mag_history, compute_magnetization(s))
            push!(energy_history, compute_energy(s, jmodel))
        end
        
        return s, mag_history, energy_history
    end
end


# EXERCÍCIO 2: NNN (8 vizinhos)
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


# PARÂMETROS E EXECUÇÃO


L = 100
num_spins = l^2
const β_crit = log(1+sqrt(2))/2

rand_ising2d(m, n=m) = rand(Int8[-1, 1], m, n)
s₀ = rand_ising2d(100)

model_nnn = nnn_model_2D(L)
s = copy(vcat(s₀...))

seed!(4649)
rng = default_rng()

# Rodar a simulação por 1.000 passos coletando os dados
niters = 1000
s_final, mag_history, energy_history = MC.run_simulation(model_nnn, s, β_crit, niters, 8, rng)

# Exibir os resultados
println("--- RESULTADOS DA SIMULAÇÃO ---")
println("Magnetização Inicial (m₀):       ", round(mag_history[1], digits=4))
println("Magnetização Final   (m_final):  ", round(mag_history[end], digits=4))
println("Energia Inicial/spin (e₀):       ", round(energy_history[1], digits=4))
println("Energia Final/spin   (e_final):  ", round(energy_history[end], digits=4))

# Mede o tempo da simulação completa
println("\n--- MEDIÇÃO DE TEMPO ---")
display(@benchmark MC.run_simulation($model_nnn, $s, $β_crit, $niters, 8, $rng))