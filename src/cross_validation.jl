using Random
using SoleModels
include("metrics.jl")

struct Prediction{M,P,T}
    fold_number::Int
    model::M
    y_predicted::P 
    true_label::T
end


function get_indices(n_samples,k)
    """
        sk-learn logic for getting indexes of each fold
    """
    
    idxs = range(1,n_samples)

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


function k_fold_CV(X,y, train_f; k=10, def_seed=123, beta=1)
    """
    Computes k-fold cross validation. Implements dataset shuffling, note that samples within wach split will not 
    be shuffled. 
    Input:
        X           samples
        y           target 
        train_f     train and get model function 
        
        k           [optional] number of folds, default => 10-fold cross validation
        def_seed    [optional] used to shuffle data
        beta        [optional] beta for FScore (default F1-Score)
    
    Output:
        metrics     Vector{Dict} containing a dictionary for each fold with the following selected metrics from StatisticalMeasures.jl:
                        - Accuracy
                        - Precision (PPV)
                        - NPV 
                        - Sensitivity
                        - FScore (default: F1Score)
                        - Kappa

        results    Vector{Prediction} containing a Prediction for each fold, where a Prediction is defined as a struct made of:
                        - fold number 
                        - trained model
                        - y_predicted 
                        - true_label (y_test)
        
    """

    n_samples = size(X,1)
    
    # shuffle del dataset 
    Random.seed!(def_seed)
    shuffle_idx = shuffle(1:n_samples)
    X_shuffled = X[shuffle_idx, :]
    y_shuffled = y[shuffle_idx]
    
    
    folds_idxs = get_indices(n_samples,k)
    all_metrics = Dict[]
    results = Prediction[]

    for i in 1:k 
        # getting the correct indexes
        test_idxs = folds_idxs[i]
        train_idxs = vcat(folds_idxs[1: end .!= i]...) # all folds except the one ad idx i

        # actually splitting the dataset
        X_test, y_test = X_shuffled[test_idxs, :], y_shuffled[test_idxs]
        X_train, y_train = X_shuffled[train_idxs, :], y_shuffled[train_idxs]

        fitted_model = train_f(X_train, y_train) # call to training function
        y_predicted = apply!(fitted_model, X_test, y_test)

        push!(all_metrics, compute_metrics(y_test, y_predicted; beta_score=beta))
        push!(results, Prediction(i, fitted_model, y_predicted, y_test))
 

    end

    return all_metrics, results

end




