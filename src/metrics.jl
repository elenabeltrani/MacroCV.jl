using StatisticalMeasures

function compute_metrics(y, y_hat; beta_score=1)

    if length(unique(y)) > 2 # handles multiclass targets
        return Dict(
            "Accuracy"          => StatisticalMeasures.Accuracy()(y_hat,y),
            "Precision"         => StatisticalMeasures.MulticlassPositivePredictiveValue()(y_hat, y),
            "Sensitivity"       => StatisticalMeasures.MulticlassTruePositiveRate()(y_hat, y),
            "NPV"               => StatisticalMeasures.MulticlassNegativePredictiveValue()(y_hat, y),
            "F1Score"           => StatisticalMeasures.MulticlassFScore(beta=beta_score)(y_hat, y),
            "Kappa"             => StatisticalMeasures.Kappa()(y_hat,y)
        )
    else
        return Dict(
            "Accuracy"          => StatisticalMeasures.Accuracy()(y_hat,y),
            "Precision"         => StatisticalMeasures.PositivePredictiveValue()(y_hat, y),
            "Sensitivity"       => StatisticalMeasures.TruePositiveRate()(y_hat, y),
            "NPV"               => StatisticalMeasures.NegativePredictiveValue()(y_hat, y),
            "F1Score"           => StatisticalMeasures.FScore(beta=beta_score)(y_hat, y),
            "Kappa"             => StatisticalMeasures.Kappa()(y_hat,y)
        )
    end

end



