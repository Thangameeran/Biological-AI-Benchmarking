# Biological AI Benchmarking

Reusable sample-level evaluation utilities for biological representations, developed as a companion portfolio project to the [EBV Foundation Model Atlas](https://github.com/Thangameeran/EBV-foundation-model-atlas).

## Scope

This newly prepared workflow compares standardized logistic regression with a PCA–logistic-regression baseline using leave-one-group-out cross-validation. It accepts multiple representations of the same biological sample units (e.g., expression-derived features or precomputed embeddings). Scaling and PCA are fitted within each training fold. All inputs must have exactly matching sample identities, labels and group assignments.

This is not a copy of the original manuscript pipeline, does not train scGPT or Geneformer, and does not reproduce the published or manuscript-associated atlas metrics. Upstream preprocessing, feature selection and embedding generation must independently be checked for leakage. Group by the independent biological unit (e.g., donor), not by individual cells. Do not interpret synthetic example metrics as biological evidence. This software is intended for research, not clinical decisions.

## Original research context

The existing atlas includes 194,153 primary cell profiles and 20 biological sample units. Original implementation and evidence remain in the upstream repository:

- [Sample-aware PCA benchmark](https://github.com/Thangameeran/EBV-foundation-model-atlas/tree/main/analysis/cell_genomics/CG1E_sample_aware_benchmark)
- [External representation transfer](https://github.com/Thangameeran/EBV-foundation-model-atlas/tree/main/analysis/cell_genomics/CG2F_GSE189141_to_GSE282400_external_transfer)
- [Original citation metadata](https://github.com/Thangameeran/EBV-foundation-model-atlas/blob/main/CITATION.cff)

The optional public-evidence importer retrieves the existing aggregate cross-donor displacement concordance source table, with commit and SHA-256 recorded. It does not regenerate that table. Review upstream licensing before redistributing it.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/benchmark.py \
  --representation expression=examples/synthetic_expression.csv \
  --representation embedding=examples/synthetic_embedding.csv \
  --out results/synthetic_demo
```

The bundled fixtures are generated, artificial sample-level features for software testing only. The term `embedding` is an example name, not an actual model output.

## Inputs and outputs

CSV inputs require `sample_id,group,label` plus one or more finite numeric feature columns. One row per sample. Multiple representations may use different feature dimensions. Training folds must contain all classes. Outputs: `predictions.csv` (held-out sample predictions), `folds.csv` (fold sizes and accuracy) and `summary.csv` (pooled accuracy, pooled balanced accuracy and mean group accuracy). These are descriptive evaluation metrics; no significance testing or nested hyperparameter optimization is implemented.

## Optional original public evidence

```bash
python scripts/import_public_evidence.py
```

Requires GitHub CLI and network access. This imports one already-public table into `evidence/`, without uploading anything. The original atlas and imported table are distinct from the synthetic benchmark example. See [methodology](docs/METHODS.md) for limitations.

## License and release

Public release and licensing of this newly prepared code must be approved by the repository owner. Upstream data and software retain their original terms. No private clinical data or unpublished local project files are included.

## Traceable original research evidence

The original cross-donor displacement concordance
source table is available in the upstream atlas:

[View original source data](https://github.com/Thangameeran/EBV-foundation-model-atlas/blob/9b32caaf1ac93c715ed817997be73b9d2f46fa13/figure_generation/Figure2/Figure2B_cross_donor_displacement_concordance/Figure2B_source_cross_donor_displacement_concordance.tsv)

The optional importer retrieves this type of public
evidence and records its provenance locally.

Downloaded research evidence is intentionally excluded
from this repository to avoid duplicating upstream data.
