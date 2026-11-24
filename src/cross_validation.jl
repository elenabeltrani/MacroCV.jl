using StatsBase
using Random
using SoleModels


abstract type CrossValidation end

Base.@kwdef struct KFold <: CrossValidation
    k::Int = 10
    seed::Int = 123
    beta::Number = 1
end

Base.@kwdef struct StratifiedKFold <: CrossValidation
    k::Int = 10
    seed::Int = 123
    beta::Number = 1
end

Base.@kwdef struct MonteCarloCV <: CrossValidation
    prop::Float64
    n_repeats::Int 
    seed::Int = 123
    beta::Number = 1
end

struct Prediction{M,P,T}
    fold_number::Int
    model::M
    y_predicted::P 
    true_label::T
end


function get_indices(y,cv_type::KFold)
    # based on sklearn logic. Implemented with shuffling. 
    k = cv_type.k
    n_samples = length(y)
    seed = cv_type.seed
    rng = Random.MersenneTwister(seed)
    idxs = shuffle(rng,1:n_samples)

    fold_sizes = fill(div(n_samples,k), k)
    r = n_samples % k # fold "resto"
    fold_sizes[begin:r] .+= 1

    folds_idxs = Vector{Int64}[]

    current = 1
    for fs in fold_sizes
        start, stop = current, current + fs -1
        current = stop +1
        push!(folds_idxs, idxs[start:stop]) 
    end

    return folds_idxs

end

function get_indices(y,cv_type::StratifiedKFold)
    # based on sklearn make_test_folds logic. Implemented with shuffling. 
    y = lowercase.(string.(y))
    k = cv_type.k

    sorted_classes = sort(unique(y))
    num_classes = length(sorted_classes)

    y_idx = [findfirst(==(class), y) for class in sorted_classes]

    y_inv = indexin(y, sorted_classes)

    temp = sort(unique(y_idx))
    class_perm = [findfirst(==(class), y_idx) for class in temp]
    y_encoded = class_perm[y_inv]
    y_order = sort(y_encoded)

    slices = [counts(y_order[i:k:end], 1:num_classes) for i in 1:k]
    allocations = reduce(vcat, transpose.(slices)) # transforms the vector into a matrix to access columns

    a = range(1,k, step=1); a = a|> collect

    test_folds = Vector{Int}(undef, length(y_encoded))
    
    rng = Random.MersenneTwister(cv_type.seed)
    
    for i in 1:num_classes
        folds_per_class = vcat(fill.(a, allocations[:,i])...)
        folds_per_class = shuffle(rng, folds_per_class)
        test_folds[y_encoded .== i] = folds_per_class
    end

    return test_folds
end


function get_indices(y, cv_type::MonteCarloCV)
    prop = cv_type.prop
    n_samples = length(y) 

    test_idxs = StatsBase.sample(1:n_samples, round(Int, prop * n_samples); replace=false) # sampling without replacement 

    return test_idxs
end

function crossValidation(X,y, train_f, cv_type::KFold)
    
    k = cv_type.k
    def_seed = cv_type.seed 
    beta = cv_type.beta
    n_samples = size(X,1)
    
    # shuffle del dataset 
    # rng = Random.MersenneTwister(def_seed)
    # shuffle_idx = shuffle(rng, 1:n_samples)
    # X_shuffled = X[shuffle_idx, :]
    # y_shuffled = y[shuffle_idx]
    
    
    folds_idxs = get_indices(y, cv_type)
    all_metrics = Dict[]
    results = Prediction[]
    models = SoleModels.DecisionTree[]

    for i in 1:k 
        # getting the correct indexes
        test_idxs = folds_idxs[i]
        train_idxs = vcat(folds_idxs[1: end .!= i]...) # all folds except the one ad idx i

        # actually splitting the dataset
        X_test, y_test = X[test_idxs, :], y[test_idxs]
        X_train, y_train = X[train_idxs, :], y[train_idxs]

        fitted_model = train_f(X_train, y_train) # call to training function
        y_predicted = apply!(fitted_model, X_test, y_test)

        push!(all_metrics, compute_metrics(y_test, y_predicted; beta_score=beta))
        push!(results, Prediction(i, fitted_model, y_predicted, y_test))
        push!(models, fitted_model)
 

    end

    return all_metrics, results, models # ritornare array di solemodels
 
end


function crossValidation(X,y, train_f, cv_type::StratifiedKFold)
    # based on sk-learn logic 
    k = cv_type.k
    def_seed = cv_type.seed
    beta=cv_type.beta
    test_folds = get_indices(y, cv_type)
    
    all_metrics = Dict[]
    results = Prediction[]
    models = SoleModels.DecisionTree[]

    for fold in 1:k
        test_idxs = findall(==(fold), test_folds)
        train_idxs = findall(!=(fold), test_folds)

        X_test, y_test = X[test_idxs, :], y[test_idxs]
        X_train, y_train = X[train_idxs, :], y[train_idxs]

        fitted_model = train_f(X_train, y_train) # call to training function
        y_predicted = apply!(fitted_model, X_test, y_test)

        push!(all_metrics, compute_metrics(y_test, y_predicted; beta_score=beta))
        push!(results, Prediction(fold, fitted_model, y_predicted, y_test))
        push!(models, fitted_model)

    end

    return all_metrics, results, models
end


function crossValidation(X,y,train_f, cv_type::MonteCarloCV)
    n_repeats = cv_type.n_repeats
    beta = cv_type.beta
    n_samples = length(y)

    all_metrics = Dict[]
    results = Prediction[]
    models = SoleModels.DecisionTree[]

    Random.seed!(cv_type.seed)
    for repeat in 1:n_repeats
        test_idxs = get_indices(y, cv_type)
        train_idxs = setdiff(1:n_samples, test_idxs)

        X_test, y_test = X[test_idxs, :], y[test_idxs]
        X_train, y_train = X[train_idxs, :], y[train_idxs]

        fitted_model = train_f(X_train, y_train) # call to training function
        y_predicted = apply!(fitted_model, X_test, y_test)

        push!(all_metrics, compute_metrics(y_test, y_predicted; beta_score=beta))
        push!(results, Prediction(repeat, fitted_model, y_predicted, y_test))
        push!(models, fitted_model)

    end

    return all_metrics, results, models
end

function cv_and_save(X, y, train_f, cv_type::CrossValidation, wd_name)

    # NOTA: per ora non stampa su file nè restituisce results 
    outputs_dir = joinpath(@__DIR__, pwd(), "results", "cv")
    mkpath(outputs_dir)

    all_metrics, results, models = crossValidation(X,y,train_f, cv_type)

    open(joinpath(outputs_dir, "$(wd_name)_cv.txt"), "w") do io
        println(io, "Cross validation method: $(cv_type)\n")

        if cv_type isa Union{KFold, StratifiedKFold}
            for i in 1: cv_type.k
                println(io,"**** Fold n. $(i) ****")

                fold_metrics = all_metrics[i]
                
                for (k,v) in fold_metrics
                    println(io,"$k: $v")
                end
                println(io,"\n")
            end

        elseif cv_type isa MonteCarloCV
            for i in 1:cv_type.n_repeats
                println(io,"**** Repetition n. $(i) ****")

                fold_metrics = all_metrics[i]
                
                for (k,v) in fold_metrics
                    println(io,"$k: $v")
                end
                println(io,"\n")
            end
        end
    end

    return models

end



