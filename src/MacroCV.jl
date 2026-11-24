module MacroCV

using Random
using SoleModels
using StatisticalMeasures
using StatsBase


export  CrossValidation,  
        KFold, 
        StratifiedKFold, 
        MonteCarloCV, 
        Prediction,
        get_indices,
        crossValidation,
        cv_and_save

include("metrics.jl")
include("cross_validation.jl")


end
