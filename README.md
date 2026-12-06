# Handwritten Digit Recognition MLOps Pipeline

A local academic MLOps project that trains a digit classifier with Kubeflow
Pipelines and serves the exported model through a Flask web application on
Kubernetes. The browser selects an image from the held-out test set and displays
its prediction, true label, confidence, and 8 x 8 grayscale image.

The current implementation includes the ML pipeline, exported inference
artifacts, web application, Docker image definition, and Kubernetes resources.
GitHub Actions and ArgoCD are planned next steps and are not implemented yet.

## Technology stack

| Area | Technologies |
| --- | --- |
| Environment | Ubuntu 24.04 on WSL 2; Docker Desktop with WSL Integration |
| Cluster/platform | Kind 0.32.0; Kubernetes 1.36.1; Kubeflow Community Distribution 26.03.1 |
| Pipeline | Python 3.12; KFP SDK 2.16.1 |
| Model | scikit-learn 1.7.2; RandomForestClassifier; Joblib 1.5.2 |
| Numerical runtime | NumPy 2.5.5; SciPy 1.18.1 |
| Web | Flask 3.1.3; Gunicorn 27.0.1; HTML, CSS, JavaScript |

Python package versions are declared in `requirements.txt`,
`webapp/requirements.txt`, and the KFP component definitions.

## Architecture and pipeline

Kubeflow runs five containerized components. Dataset and model artifacts connect
the tasks and are stored in the platform's SeaweedFS-backed artifact storage.

| Component | Input | Output / purpose |
| --- | --- | --- |
| Load Data | Built-in `sklearn.datasets.load_digits()` | Compressed dataset with `X` and `y` |
| Prepare Data | Raw dataset | Stratified training/test split, stored as two datasets |
| Train Model | Training dataset | Joblib-serialized Random Forest model |
| Evaluate Model | Model and test dataset | Accuracy, macro precision, macro recall, macro F1 |
| Prediction | Model, test dataset, `sample_index` | JSON artifact with one prediction and confidence |

Prediction explicitly waits for Evaluate Model to finish. Evaluation records
metrics; it does not enforce a minimum-accuracy deployment threshold.

The trained model and test dataset are exported to `artifacts/`, then copied into
the web application image. The web application performs inference using those
files. A browser prediction does not start a Kubeflow run or retrain the model.

## Dataset and recorded result

| Property | Value |
| --- | --- |
| Dataset | scikit-learn Digits: 1,797 samples, ten classes (0-9) |
| Image representation | 8 x 8 pixels; 64 features; intensity range 0-16 |
| Split | 1,437 training samples / 360 test samples |
| Split configuration | `test_size=0.2`, `stratify=y`, `random_state=42` |
| Classifier | 100 trees, `random_state=42`, `n_jobs=2` |
| Recorded test accuracy | **96.11%** |

The accuracy above is the recorded result of the completed local run. The web
application recomputes accuracy from the bundled model and test set at startup.
The other metrics are available in the Kubeflow Evaluate Model task; their
numeric results are not stored in this repository snapshot.

## Repository layout

- `requirements.txt`: pipeline/development dependencies.
- `pipeline/components.py`: five KFP component definitions.
- `pipeline/pipeline.py`: task graph and compilation entry point.
- `pipeline/digits-pipeline.yaml`: compiled KFP v2 pipeline specification.
- `artifacts/model.joblib`: exported trained model, intentionally versioned.
- `artifacts/test_data.npz`: exported test set (`X`, `y`), intentionally versioned.
- `webapp/app.py`: Flask routes and inference.
- `webapp/requirements.txt`: inference and WSGI dependencies.
- `webapp/templates/index.html`: browser interface with embedded CSS/JavaScript.
- `infrastructure/kind-config.yaml`: single-node Kind configuration with a pinned node digest.
- `infrastructure/docker/Dockerfile`: non-root Gunicorn application image.
- `infrastructure/kubernetes/`: Namespace, Deployment, and ClusterIP Service.

## Python environment and local web application

Run the commands below from the repository root in Ubuntu. A new environment can
be prepared with the declared dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r webapp/requirements.txt
python -m pip check
```

For an existing environment, inspect its installed packages before installing
anything. Gunicorn is installed by the Dockerfile; it may not yet be installed
in a development environment used only with Flask's CLI.

With both exported artifact files present, start the local development server:

```bash
python -m flask --app webapp.app run --host 127.0.0.1 --port 8000
```

Alternatively, after installing the web requirements, use Gunicorn:

```bash
gunicorn --bind 127.0.0.1:8000 --workers 1 --access-logfile - webapp.app:app
```

Open http://127.0.0.1:8000. The Flask development server is intended for local
development; the container uses Gunicorn. No debug mode is required.

## Compile and run the ML pipeline

From the repository root with the Python environment activated:

```bash
python -m pipeline.pipeline
```

This compiles `pipeline/digits-pipeline.yaml`; compilation does not train a
model. Upload the YAML through the existing Kubeflow Pipelines UI and create a
run with, for example, `sample_index=0`.

### Export artifacts

After a successful run, export the raw payloads from the same run's artifacts:

| Pipeline output | Repository destination |
| --- | --- |
| Train Model: `trained_model` | `artifacts/model.joblib` |
| Prepare Data: `test_data` | `artifacts/test_data.npz` |

The test dataset must contain arrays named `X` and `y`. Use the model and test set
from the same run and keep the serialization package versions consistent.
Load only trusted Joblib artifacts.

The files were exported from SeaweedFS in the local platform. Storage URIs and
the original export commands are not included here; use the authenticated
artifact access available in your Kubeflow installation. A clean checkout can
serve the versioned artifacts without repeating training.

## Docker

Build with the repository root as the build context:

```bash
docker build -f infrastructure/docker/Dockerfile -t digits-webapp:1.0 .
docker run --rm --name digits-webapp-local \
  -p 127.0.0.1:8000:8000 digits-webapp:1.0
```

The image includes the model and test dataset, runs as UID 10001, and starts one
Gunicorn worker on port 8000. `.dockerignore` allows only the current application
files and the two exported artifacts into the build context.

## Kubernetes on the existing Kind cluster

Prerequisites: the existing `digits-mlops` Kind cluster and its kubeconfig at
`$HOME/.kube/digits-mlops.yaml`. These commands target that file and context
explicitly and do not change another cluster's current context.

```bash
kind load docker-image digits-webapp:1.0 --name digits-mlops

lab_kubeconfig="$HOME/.kube/digits-mlops.yaml"
kubectl --kubeconfig "$lab_kubeconfig" --context kind-digits-mlops \
  apply -f infrastructure/kubernetes/namespace.yaml
kubectl --kubeconfig "$lab_kubeconfig" --context kind-digits-mlops \
  apply -f infrastructure/kubernetes/deployment.yaml
kubectl --kubeconfig "$lab_kubeconfig" --context kind-digits-mlops \
  apply -f infrastructure/kubernetes/service.yaml
kubectl --kubeconfig "$lab_kubeconfig" --context kind-digits-mlops \
  rollout status deployment/digits-webapp -n digits-app --timeout=180s
kubectl --kubeconfig "$lab_kubeconfig" --context kind-digits-mlops \
  get pods,services -n digits-app
kubectl --kubeconfig "$lab_kubeconfig" --context kind-digits-mlops \
  port-forward --address 127.0.0.1 -n digits-app service/digits-webapp 8080:80
```

Keep port-forward running and open http://127.0.0.1:8080. The Service maps port 80
to container port 8000. Readiness and liveness probes call `/healthz`. The
`digits-app` namespace disables automatic Istio sidecar injection.

## API

| Method | Path | Behavior |
| --- | --- | --- |
| GET | `/` | HTML interface |
| GET | `/healthz` | Model class and number of test samples |
| GET | `/api/predict/<sample_index>` | Prediction, true label, confidence, accuracy, correctness, and pixels |

For the recorded 360-sample test set, valid indices are 0-359. An out-of-range
non-negative integer returns JSON with HTTP 400. Negative or non-integer paths
do not match the Flask route and return HTTP 404.

```bash
curl -fsS http://127.0.0.1:8080/healthz
curl -fsS http://127.0.0.1:8080/api/predict/0
```

Use port 8000 instead when running the application directly or with Docker.
Confidence is the largest Random Forest class probability, not an independently
calibrated guarantee that a prediction is correct.

## Reproducibility and scope

The local platform uses a reduced Kubeflow 26.03.1 installation. Its adapted
`example-digits/kustomization.yaml` currently resides in a separate
`kubeflow-manifests` checkout and is not included in this repository. Therefore,
a full platform rebuild is not yet self-contained. The intended follow-up is to
version the small adaptation and exact upstream revision without vendoring the
entire Kubeflow repository.

This is a local educational demo. It selects held-out dataset images rather than
accepting drawings or image uploads. It does not include CI/CD, authentication
for the web application, or automated model promotion. GitHub Actions and
ArgoCD will be documented after they are implemented.
