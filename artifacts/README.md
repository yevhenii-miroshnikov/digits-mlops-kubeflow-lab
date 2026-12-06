# Exported ML Artifacts

The artifacts were exported from a successful Kubeflow Pipelines run.

## Source

- Pipeline: digits-mlops-pipeline
- Experiment: digits-recognition-experiment
- Run: digits-run-01
- Run ID: 11c21f6d-0175-4338-8736-dae569c37709
- Artifact storage: SeaweedFS

## Files

- model.joblib: trained RandomForestClassifier with 100 trees
- test_data.npz: 360 test samples with 64 features each

## Recorded evaluation

| Metric | Value |
| --- | --- |
| Accuracy | 96.11% |
| Macro Precision | 96.20% |
| Macro Recall | 96.07% |
| Macro F1 | 96.07% |

## Export procedure

1. Locate the trained_model and test_data artifacts in the completed run.
2. Obtain their storage URIs from Kubeflow Pipelines.
3. Establish local port-forwarding to the SeaweedFS S3 service.
4. Use boto3 and the existing Kubernetes artifact storage credentials.
5. Download the artifacts from the mlpipeline bucket.
6. Save them as model.joblib and test_data.npz.
7. Verify the exported model without retraining.

Credentials must never be committed to Git.

The exported files are intentionally versioned because the Docker
image requires both files for standalone inference.

Artifact integrity can be verified from the repository root:

    sha256sum -c artifacts/SHA256SUMS
