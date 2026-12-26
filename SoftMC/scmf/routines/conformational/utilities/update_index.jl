-4.447993018761061
ex(coord, geometry)
    @unpack NP, bin_width, periodic = geometry

    ndim = length(bin_width)
    if ndim == 1
        i1 = floor(Int, coord[3] / bin_width[1]) + 1
        return (i1, ), CartesianIndex(i1)
    elseif ndim == 2
        i2 = floor(Int, coord[3] / bin_width[2]) + 1
        i1 = floor(Int, coord[2] / bin_width[1]) + 1
        return (i1, i2), CartesianIndex(i1, i2)
    elseif ndim == 3
        i3 = floor(Int, coord[3] / bin_width[3]) + 1
        i2 = floor(Int, coord[2] / bin_width[2]) + 1
        i1 = floor(Int, coord[1] / bin_width[1]) + 1
        return (i1, i2, i3), CartesianIndex(i1, i2, i3)
    else
        error("Unsupported ndim = $ndim")
    end

    # @inline function build_index(coord, bin_width)
    # ndim = length(bin_width)
    # if ndim == 1
    #     i1 = floor(Int, coord[3] / bin_width[1]) + 1
    #     return (i1, ), CartesianIndex(i1)
    # elseif ndim == 2
    #     i2 = floor(Int, coord[3] / bin_width[2]) + 1
    #     i1 = floor(Int, coord[2] / bin_width[1]) + 1
    #     return (i1, i2), CartesianIndex(i1, i2)
    # elseif ndim == 3
    #     i3 = floor(Int, coord[3] / bin_width[3]) + 1
    #     i2 = floor(Int, coord[2] / bin_width[2]) + 1
    #     i1 = floor(Int, coord[1] / bin_width[1]) + 1
    #     return (i1, i2, i3), CartesianIndex(i1, i2, i3)
    # else
    #     error("Unsupported ndim = $ndim")
    # end
end
