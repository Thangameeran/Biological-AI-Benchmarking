# Methodology and limitations

1. Align independently prepared sample-level feature tables by unique sample ID and verify matching group and label metadata.
2. Use identical leave-one-group-out splits for every representation.
3. Fit feature scaling, optional PCA, and fixed logistic regression within each training fold. PCA dimensionality is capped by training sample count and available features.
4. Evaluate held-out predictions. Report pooled accuracy, pooled balanced accuracy (average per-class recall), and the unweighted mean of group accuracies.

The approach assumes groups represent independent biological units and labels are suitable for classification. It does not create pseudobulk features, correct batch effects, fit foundation models, perform significance testing or establish biological fidelity. The classifier and dimensionality are fixed in advance; use nested group-aware validation if tuning them. Group-level uncertainty is not estimated. If upstream embeddings or features were fit using held-out samples, fold-local transformations alone cannot guarantee leakage-free results.

The synthetic fixtures demonstrate functionality only. The optional atlas evidence import is an exact copy of an already-public aggregate table and is not a result of this new workflow. No claims about actual performance follow from the fixture results.
