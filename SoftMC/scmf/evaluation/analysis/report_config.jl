function report_config(io :: IO, n_iter, scmf_system)
    conf = scmf_system.configuration[1]
    num_chains = length(conf)
    sum_e2 = 0.0
    avg_alpha = 0.0
    for i in 1:num_chains
        for v in 1:3
            sum_e2 += (conf[i][v, 1] - conf[i][v, end])^2
        end
        avg_alpha += sum(conf[i][4, :])
    end
    sum_e2 /= num_chains

    avg_alpha = avg_alpha/num_chains/size(conf[1], 2) - 1.0

    # filename = "end_to_end_data.txt"
    # open(filename, "a") do f
        println(io, "$n_iter, $sum_e2, $avg_alpha")
    # end


    @unpack p_sample = scmf_system.numerics
    if n_iter % round(Int, 10.0/p_sample) == 0
        # Every 100 iterations, write out the full configuration.
        # Open file "configuration_out.txt" in write mode (this erases old data).
        open("configuration_out.txt", "w") do configfile
            # Here we assume scmf_system.configuration[1] is a 3D array:
            # (coordinate, bead index, chain index)
            num_chains = length(conf)
            num_beads = size(conf[1], 2)
            println(num_chains)
            println(num_beads)
            for chain in 1:num_chains
                for bead in 1:num_beads
                    coords = conf[chain][:, bead]
                    # Write each bead's coordinates
                    println(configfile, "$bead ", join(string.(coords), " "))
                end
            end
        end
    end
end


function report_config(scmf_system)
    conf = scmf_system.configuration[1]
    

    # Every 100 iterations, write out the full configuration.
    # Open file "configuration_out.txt" in write mode (this erases old data).
    open("configuration_out.txt", "w") do configfile
        # Here we assume scmf_system.configuration[1] is a 3D array:
        # (coordinate, bead index, chain index)
        num_chains = num_chains = length(conf)
        num_beads = size(conf[1], 2)
        for chain in 1:num_chains
            for bead in 1:num_beads
                coords = conf[chain][:, bead]
                # Write each bead's coordinates
                println(configfile, "$bead ", join(string.(coords), " "))
            end
        end
    end
end