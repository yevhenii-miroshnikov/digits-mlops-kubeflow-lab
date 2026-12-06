
# Handwritten Digit Recognition MLOps Pipeline

A local MLOps project that trains a Random Forest classifier with Kubeflow
Pipelines, packages approved model artifacts into a Flask application, and
delivers application updates through GitHub Actions, GHCR, and Argo CD.

The browser displays predictions for selected images from the held-out Digits
test set. It shows the image, true label, predicted digit, confidence, and model
accuracy. Drawing recognition and image uploads are outside the current scope.

## Architecture

```mermaid
flowchart TD
  K["Kubeflow: five ML tasks"] --> S["SeaweedFS artifacts"]
  S -->|"Manual export and approval"| R["Git: code, model, test set"]
  R --> C["GitHub Actions: test and build"]
  C --> I["GHCR: image tagged with commit SHA"]
  C -->|"Bot commit updates Deployment"| R
  R --> A["Argo CD: reconcile main"]
  A --> D["Kind: Flask Deployment"]
  I -->|"Image pull"| D
  B[Browser] -->|"Local port-forward via Service"| D
```

Training and application delivery are separate processes. A web request performs
inference with the bundled model; it does not start a pipeline run. Model export
and promotion remain manual. CI builds the application without retraining.

## Stack and local environment

| Area | Configuration |
| --- | --- |
| Host used | Windows 11; Ubuntu 24.04 on WSL 2; Docker Desktop WSL Integration |
| Local resources used | 32 GB host RAM; WSL limit 20 GB RAM, 8 logical CPUs, 4 GB swap |
| Container/cluster tools | Docker Engine 29.9.2; Kind 0.32.0; Kubernetes/kubectl 1.36.1; Kustomize 5.8.1 |
| ML platform | Reduced Kubeflow Community Distribution 26.03.1; SeaweedFS artifact storage |
| Python/pipeline | Python 3.12; KFP SDK 2.16.1 |
| Model/runtime | scikit-learn 1.7.2; NumPy 2.5.5; SciPy 1.18.1; Joblib 1.5.2 |
| Web serving | Flask 3.1.3; Gunicorn 27.0.1; HTML/CSS/JavaScript |
| Delivery | GitHub Actions; GitHub Container Registry; Argo CD 3.6.4, Non-HA |

Python package versions are declared in `requirements.txt`,
`webapp/requirements.txt`, and KFP component definitions. Host/platform versions
describe the lab setup; this repository does not install or enforce all host
prerequisites.

The following Linux kernel settings were used in the WSL environment:

| Parameter | Value |
| --- | ---: |
| `fs.inotify.max_user_instances` | 8192 |
| `fs.inotify.max_user_watches` | 1255360 |

These settings and the reduced Kubeflow configuration supported the local
deployment within the available hardware resources.

## Dataset, model, and recorded results

The built-in scikit-learn Digits dataset contains 1,797 grayscale images of ten
classes, 0–9. Each image has 8 × 8 pixels, represented by 64 features with
intensities from 0 to 16. The pipeline uses a stratified 80/20 split with
`random_state=42`: 1,437 training samples and 360 test samples.

`RandomForestClassifier` uses 100 trees, `random_state=42`, and `n_jobs=2`.

| Metric | Recorded test result |
| --- | ---: |
| Accuracy | 96.11% |
| Macro precision | 96.20% |
| Macro recall | 96.07% |
| Macro F1 | 96.07% |

These are results of the completed local Kubeflow run, recorded in
[`artifacts/README.md`](artifacts/README.md). Experiment:
`digits-recognition-experiment`; run: `digits-run-01`; run ID:
`11c21f6d-0175-4338-8736-dae569c37709`. The application recomputes accuracy from
the bundled model and test set at startup. Confidence is the largest predicted
class probability, not a calibrated guarantee of correctness.

## Five pipeline components

| Task | Inputs | Outputs and behavior |
| --- | --- | --- |
| Load Data | Built-in `load_digits()` | Raw dataset artifact containing `X` and `y` |
| Prepare Data | Raw dataset | Stratified training and test dataset artifacts |
| Train Model | Training dataset | Joblib model artifact, `trained_model` |
| Evaluate Model | Model and test dataset | Accuracy, macro precision, macro recall, macro F1 metrics |
| Prediction | Model, test dataset, `sample_index` | JSON artifact with one prediction, true label, confidence, and correctness |

```mermaid
flowchart TD
  L["Load Data"] -->|"raw_data"| P["Prepare Data"]
  P -->|"train_data"| T["Train Model"]
  P -->|"test_data"| E["Evaluate Model"]
  T -->|"trained_model"| E
  P -->|"test_data"| R["Prediction"]
  T -->|"trained_model"| R
  E -.->|"Execution dependency"| R
  E --> M["Evaluation metrics"]
  R --> J["Prediction JSON"]
```

Artifact dependencies connect the tasks. Prediction also explicitly waits for
Evaluate Model. Evaluation logs metrics without enforcing an automatic model
promotion threshold. Each lightweight component uses `python:3.12-slim` and
declares its own runtime packages. Pipeline task caching is enabled in the
compiled specification.

## Repository layout

| Path | Purpose |
| --- | --- |
| `pipeline/components.py` | Five KFP components |
| `pipeline/pipeline.py` | Task graph and compiler entry point |
| `pipeline/digits-pipeline.yaml` | Compiled KFP v2 specification |
| `artifacts/` | Approved model, test set, SHA256 sums, run provenance |
| `webapp/app.py` | Flask routes, artifact loading, inference |
| `webapp/templates/index.html` | Browser interface, embedded styles and JavaScript |
| `requirements.txt` | Pipeline/development dependencies |
| `webapp/requirements.txt` | Inference and web dependencies |
| `tests/test_webapp.py` | Seven automated unittest tests |
| `infrastructure/kind-config.yaml` | One-node Kind cluster with node image digest |
| `infrastructure/kubeflow/` | Small Kubeflow adaptation and exact upstream revision |
| `infrastructure/docker/Dockerfile` | Non-root application image and Gunicorn command |
| `infrastructure/kubernetes/` | Namespace, Deployment, Service |
| `infrastructure/argocd/application.yaml` | GitOps Application definition |
| `.github/workflows/ci.yaml` | Test, publish, and Deployment update jobs |
| `.gitignore`, `.dockerignore` | Local-file exclusions and Docker context allowlist |

## Local endpoints

The following ports were used in the lab:

| Component | Local address | Target |
| --- | --- | --- |
| Standalone Flask/Gunicorn | http://127.0.0.1:8000 | Local web server |
| Kubeflow Dashboard | http://127.0.0.1:8080 | Istio ingress gateway, port 80 |
| Kubernetes web application | http://127.0.0.1:8081 | Application Service, port 80 |
| Argo CD | https://127.0.0.1:8082 | Argo CD server, port 443 |
| SeaweedFS S3 API | http://127.0.0.1:19000 | SeaweedFS Service, port 9000 |

Port-forwarding is used for local access. Kubernetes, Kubeflow, and Argo CD
continue their internal operations without open browser sessions or local
port-forward processes.

## Python setup and local inference

All shell examples below use **Ubuntu Bash**. Run project commands from the
repository root. These instructions describe reproduction; they are not an
instruction to rebuild an already working lab environment.

```bash
git clone https://github.com/yevhenii-miroshnikov/digits-mlops-kubeflow-lab.git
cd digits-mlops-kubeflow-lab

python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt -r webapp/requirements.txt
python -m pip check

sha256sum -c artifacts/SHA256SUMS
```

The two committed artifacts allow inference without a new training run.
Only load trusted Joblib files: deserialization can execute code.

```bash
gunicorn --bind 127.0.0.1:8000 --workers 1 \
  --worker-class gthread --threads 4 --access-logfile - webapp.app:app
```

Open http://127.0.0.1:8000.

For local development, the alternative is:

```bash
python -m flask --app webapp.app run --host 127.0.0.1 --port 8000
```

| Method | Route | Response |
| --- | --- | --- |
| GET | `/` | HTML interface |
| GET | `/healthz` | Status, model class, number of test samples |
| GET | `/api/predict/<int:sample_index>` | Prediction, true label, confidence, accuracy, correctness, and pixel array |

Indices 0–359 are valid for the bundled test set. Out-of-range non-negative
integers return JSON with HTTP 400; negative and non-integer paths return 404.

## Reproduce Kind and the reduced Kubeflow configuration

Docker Desktop must be running with Linux containers and Ubuntu WSL Integration.
Use a dedicated kubeconfig to avoid changing another lab's configuration.

The following cluster creation command is for a **fresh environment only**;
skip it when `digits-mlops` already exists.

```bash
LAB_ROOT="$PWD"
LAB_KUBECONFIG="$HOME/.kube/digits-mlops.yaml"

mkdir -p "$HOME/.kube"

kind create cluster --name digits-mlops \
  --config "$LAB_ROOT/infrastructure/kind-config.yaml" \
  --kubeconfig "$LAB_KUBECONFIG"

chmod 600 "$LAB_KUBECONFIG"
```

Define this helper in each terminal used for subsequent Kubernetes examples:

```bash
k() {
  kubectl --kubeconfig "$HOME/.kube/digits-mlops.yaml" \
    --context kind-digits-mlops "$@"
}

k get nodes
```

The Kind manifest pins `kindest/node:v1.36.1` by digest. Kubeflow's small
adaptation retains Pipelines, Dashboard, authentication, user namespace, and
required common services. Optional training/serving/notebook components are
disabled. This is a reduced platform installation, not standalone KFP.

The relative resource paths require the upstream repository structure. Check
out the recorded revision in a separate directory; do not apply the adaptation
directly from `infrastructure/kubeflow/`.

```bash
# From the project root; choose a NEW directory for this upstream checkout.

UPSTREAM_DIR="$HOME/projects/kubeflow-manifests-reproduction"
UPSTREAM_REVISION="$(tr -d '\r\n' < infrastructure/kubeflow/upstream-revision.txt)"

git clone https://github.com/kubeflow/community-distribution.git "$UPSTREAM_DIR"

git -C "$UPSTREAM_DIR" checkout --detach "$UPSTREAM_REVISION"

mkdir -p "$UPSTREAM_DIR/example-digits"

cp infrastructure/kubeflow/kustomization.yaml \
  "$UPSTREAM_DIR/example-digits/kustomization.yaml"

kustomize build "$UPSTREAM_DIR/example-digits" \
  > /tmp/digits-kubeflow-rendered.yaml

k apply --server-side --force-conflicts \
  -f /tmp/digits-kubeflow-rendered.yaml

k get pods -A
```

The recorded revision is
`f09f3eeaa25cc852665f460497a42b7fc68639ac` (release 26.03.1).

On a fresh installation, CRDs and admission services may not be ready during
the first apply. Inspect errors and readiness, then repeat the same apply after
dependencies become ready. Do not ignore unrelated errors or run an endless
retry loop. Allow time for image pulls and platform startup.

The following readiness checks were useful during installation:

```bash
k wait --for=condition=Established crd --all --timeout=120s

k rollout status deployment/cert-manager-webhook \
  -n cert-manager --timeout=180s
```

After successful application of all manifests, verify the platform:

```bash
k wait --for=condition=Ready pods --all \
  -n kubeflow --timeout=300s

k get pods -A
k get pvc -n kubeflow
k get profiles
```

Access the gateway in a separate terminal with the `k` helper defined:

```bash
k -n istio-system port-forward --address 127.0.0.1 \
  service/istio-ingressgateway 8080:80
```

Open http://127.0.0.1:8080 and use the local Kubeflow account configured for the
installation. Treat upstream demo authentication as local-only; keep passwords
and Kubernetes credentials out of Git and screenshots.

## Compile, execute, and export a pipeline run

With the project's Python environment active:

```bash
python -m pipeline.pipeline
```

This writes `pipeline/digits-pipeline.yaml`; compilation does not train a model.

In Kubeflow Pipelines, upload the YAML, create an experiment/run, and set
`sample_index`, for example `0`. Confirm that all five tasks complete, then
inspect task logs, evaluation metrics, and prediction output. Cached tasks may
reuse previous outputs when their inputs and definitions match.

### Manual artifact promotion

1. In the completed run, locate Train Model → `trained_model` and Prepare Data
   → `test_data`. Copy their actual artifact URIs from that run.

2. Forward the SeaweedFS S3-compatible service in another terminal:

   ```bash
   k -n kubeflow port-forward --address 127.0.0.1 \
     service/seaweedfs 19000:9000
   ```

3. Use an authenticated S3 client, such as the `boto3` export method used in this
   lab, with endpoint `http://127.0.0.1:19000` and the installation's existing
   artifact-store credentials.

   The recorded artifacts were in bucket `mlpipeline`. Kubeflow displayed
   artifact URIs with the `minio://` scheme, although the actual storage
   backend was SeaweedFS with an S3-compatible API.

   Resolve exact object keys from the two URIs rather than guessing a path
   from the run ID. Keep credentials private and out of shell tracing.

4. Download the raw model and test-dataset payloads from the **same run** to
   `artifacts/model.joblib` and `artifacts/test_data.npz`. The latter must contain
   arrays named `X` and `y`. `boto3` is an optional export tool, not a declared
   application dependency; the repository does not include an export script.

5. Inspect and approve the new model locally using compatible serialization
   packages. Update `artifacts/README.md` with the run ID and measured metrics.

6. Only after approving intentionally replaced artifacts, regenerate the sums:

   ```bash
   sha256sum artifacts/model.joblib artifacts/test_data.npz \
     > artifacts/SHA256SUMS

   sha256sum -c artifacts/SHA256SUMS

   python -m unittest discover -s tests -v
   ```

7. Commit the approved artifacts, updated checksums, and provenance documentation.
   Once these changes reach `main`, the CI/CD workflow can package the updated
   model into a new application image.

Exact object URIs and private credentials from the original run are not
versioned. Re-export therefore needs access to a live, authorized installation;
ordinary inference and image builds use the versioned payloads directly.

The application does not need a connection to SeaweedFS or Kubeflow during
inference because the approved artifacts are bundled into its Docker image.

## Container image

The final audited Deployment references:

```text
ghcr.io/yevhenii-miroshnikov/digits-mlops-kubeflow-lab:7879917892c88dd87b0a222b7a5f21600219dfe1
```

Run the published image locally:

```bash
IMAGE=ghcr.io/yevhenii-miroshnikov/digits-mlops-kubeflow-lab:7879917892c88dd87b0a222b7a5f21600219dfe1

docker pull "$IMAGE"

docker run --rm --name digits-webapp-demo \
  -p 127.0.0.1:8000:8000 "$IMAGE"
```

For a manual local build, use the repository root as the build context:

```bash
docker build \
  -f infrastructure/docker/Dockerfile \
  -t digits-webapp:local .

docker run --rm --name digits-webapp-demo \
  -p 127.0.0.1:8000:8000 digits-webapp:local
```

Run only one of these local container examples at a time, and ensure the
selected container name and host port are available.

The image includes both ML artifacts, runs as UID 10001, and starts Gunicorn on
port 8000 with **one `gthread` worker and four threads**.

`.dockerignore` allows only the current web application files and the two
payloads into the build context, apart from Docker's required build metadata.
Add any future application assets to that allowlist explicitly.

## Kubernetes application

The manifests define namespace `digits-app`, a one-replica Deployment, and a
ClusterIP Service. Istio sidecar injection is disabled for this namespace.
Service port 80 targets container port 8000.

| Resource | Configuration |
| --- | --- |
| Deployment | `digits-webapp` |
| Namespace | `digits-app` |
| Replicas | 1 |
| Image pull policy | `IfNotPresent` |
| Service type | ClusterIP |
| Service port | 80 |
| Container port | 8000 |
| CPU request | 100m |
| CPU limit | 1 |
| Memory request | 128Mi |
| Memory limit | 512Mi |

Both Kubernetes probes use `/healthz`.

| Probe | Initial delay | Period | Timeout |
| --- | ---: | ---: | ---: |
| Readiness | 3 seconds | 5 seconds | 3 seconds |
| Liveness | 15 seconds | 10 seconds | 3 seconds |

Readiness determines whether the container is ready to receive traffic.
Repeated liveness failures can trigger a container restart.

The preferred delivery path is Argo CD, described below. For an initial manual
deployment before GitOps ownership is established, create the Namespace first:

```bash
k apply -f infrastructure/kubernetes/namespace.yaml

k apply -f infrastructure/kubernetes/deployment.yaml

k apply -f infrastructure/kubernetes/service.yaml

k -n digits-app rollout status deployment/digits-webapp --timeout=180s

k -n digits-app get pods,services
```

The final manifests pull from GHCR; loading the old `digits-webapp:1.0` image
into Kind is no longer part of this deployment path. Public package access is
required for the lab's unauthenticated image pulls because no
`imagePullSecrets` are configured.

Access the application in a separate terminal:

```bash
k -n digits-app port-forward --address 127.0.0.1 \
  service/digits-webapp 8081:80
```

Verify the HTTP endpoints:

```bash
curl -fsS http://127.0.0.1:8081/healthz

curl -fsS http://127.0.0.1:8081/api/predict/0
```

Open http://127.0.0.1:8081.

Keep the port-forward process running while accessing the application. If a
deployment replaces the selected Pod, the port-forward connection may need
to be restarted.

## Argo CD: pinned Non-HA installation and Application

On a fresh lab cluster, install the recorded version rather than an unpinned
`stable` URL. Skip installation when Argo CD is already installed.

```bash
k create namespace argocd

k label namespace argocd istio-injection=disabled

k apply -n argocd --server-side --force-conflicts \
  -f https://raw.githubusercontent.com/argoproj/argo-cd/v3.6.4/manifests/install.yaml
```

Verify the readiness of the Argo CD components:

```bash
k wait --for=condition=Available deployment \
  --all -n argocd --timeout=300s

k rollout status statefulset/argocd-application-controller \
  -n argocd --timeout=300s

k -n argocd get pods
```

Create the declarative Application resource:

```bash
k apply -f infrastructure/argocd/application.yaml

k -n argocd get application digits-webapp
```

Open the Argo CD interface in a separate terminal:

```bash
k -n argocd port-forward --address 127.0.0.1 \
  service/argocd-server 8082:443
```

Open https://127.0.0.1:8082. A local self-signed certificate warning is expected.
Obtain the initial admin credential privately using the official installation
instructions; do not commit it or include it in screenshots.

The Application tracks this repository's `main` branch at
`infrastructure/kubernetes`, uses the `default` AppProject, and targets
`digits-app` on the in-cluster API server.

| Application setting | Value |
| --- | --- |
| Target revision | `main` |
| Source path | `infrastructure/kubernetes` |
| Destination server | `https://kubernetes.default.svc` |
| Destination namespace | `digits-app` |
| AppProject | `default` |
| Automated synchronization | Enabled |
| Self-healing | Enabled |
| Automatic pruning | Disabled |

Automated synchronization applies the desired state from Git.
`selfHeal: true` also allows Argo CD to correct configuration changes made
directly in Kubernetes.

`prune: false` deliberately prevents automatic deletion of resources removed
from Git.

The Application manages the web application's Kubernetes resources, not the
entire Kubeflow or Kind installation.

For a fork, the existing Application `repoURL` and tracked image belong to this
repository. Adapt those values to your fork before applying; do not expect an
unmodified fork to deploy its own code.

## CI/CD and GitOps

`.github/workflows/ci.yaml` runs for pull requests targeting `main`, pushes to
`main`, and manual dispatches. Publishing jobs additionally require the main
branch and a non-PR event.

| Job | Work | Permissions |
| --- | --- | --- |
| `test` | Install declared packages; `pip check`; verify artifact sums; check Python syntax; compile KFP YAML; run seven tests | `contents: read` |
| `build` | After tests, build image, authenticate with `GITHUB_TOKEN`, publish `ghcr.io/${repository}:${GITHUB_SHA}` | `contents: read`, `packages: write` |
| `update-manifest` | After publishing, update only Deployment image, commit as `github-actions[bot]`, push to main | `contents: write` |

```mermaid
flowchart TD
  F["Developer: feature branch"] --> P["Pull Request"]
  P --> T["Automated tests"]
  T -->|"Successful checks and manual approval"| M["Merge into main"]
  M --> C["GitHub Actions: test"]
  C -->|"Success"| B["Build Docker image"]
  B --> G["Publish SHA-tagged image to GHCR"]
  G --> U["Update deployment.yaml"]
  U --> R["Bot commit to main"]
  R --> A["Argo CD: automated synchronization"]
  A --> K["Kubernetes: Deployment rollout"]
  G -->|"Image pull"| K
  K --> W["Updated Flask application"]
```

The update job checks that main has not advanced before changing the manifest.
It does not force-push. A narrow concurrent-update race can still cause a normal
push rejection.

Configure repository Actions permissions to allow the intended bot write;
there is no external PAT in the workflow. Make the GHCR package public for the
lab's anonymous cluster pulls.

GitHub does not trigger a new push workflow from a push made with this
workflow's `GITHUB_TOKEN`.

The developer reviews and merges PRs after CI. Branch protection is not
configured in this lab, so successful checks are reviewed manually before
merging.

GitHub Actions never accesses the local cluster: Argo CD observes the resulting
Git commit and Kubernetes pulls the published image.

The audited final sequence is PR [#2](https://github.com/yevhenii-miroshnikov/digits-mlops-kubeflow-lab/pull/2)
→ merge `7879917` → successful
[CI/CD run](https://github.com/yevhenii-miroshnikov/digits-mlops-kubeflow-lab/actions/runs/47678203360)
→ image tagged `7879917892c88dd87b0a222b7a5f21600219dfe1` → bot commit
`71ebda5` updates the Deployment.

Different source-image and manifest commit SHAs are expected in this flow.

For documentation-only changes, `[skip ci]` may be included in the commit
message to avoid an unnecessary application image rebuild. It should not be
used to bypass validation of application or infrastructure changes.

## Automated and local validation

```bash
python -m pip check

sha256sum -c artifacts/SHA256SUMS

python -m pipeline.pipeline

python -m unittest discover -s tests -v
```

Seven tests cover artifact shape/model identity, the homepage, health route,
valid predictions including test-set boundaries, out-of-range indices, negative
indices, and non-integer paths.

The final application CI run passed all seven tests, artifact verification,
pipeline compilation, image publication, and manifest update.

The suite uses Flask's test client; it does not exercise Gunicorn, container
networking, Kubernetes probes, or concurrency.

### End-to-end delivery demonstration

The complete GitOps delivery workflow was demonstrated in
[Pull Request #1](https://github.com/yevhenii-miroshnikov/digits-mlops-kubeflow-lab/pull/1).

The change added technology stack labels to the web interface and introduced
the declarative Argo CD Application configuration into the repository.

After merging the pull request:

1. GitHub Actions repeated the automated tests.
2. A new Docker image was built and published to GHCR.
3. The workflow updated the Kubernetes Deployment manifest in Git.
4. Argo CD detected the updated desired state.
5. Kubernetes deployed the new application image.
6. The updated web interface was verified in the browser.

No manual Docker image build, `kind load`, Deployment apply, or Argo CD Sync
operation was required after the merge.

### Kubernetes and Argo CD self-healing

Two separate recovery mechanisms were demonstrated:

- Kubernetes replaced a manually deleted application Pod while preserving the
  desired replica count.
- Argo CD restored the Deployment replica count from 2 to the Git-defined
  value of 1 after a manual scaling operation, without a new Git commit.

Kubernetes maintains the state declared in cluster resources, while Argo CD
reconciles those resources with the desired configuration stored in Git.

### Gunicorn concurrency improvement

An earlier sync-worker image had three container restarts caused by failed
Kubernetes liveness probes, as confirmed by Kubernetes Events.

[Pull Request #2](https://github.com/yevhenii-miroshnikov/digits-mlops-kubeflow-lab/pull/2)
changed Gunicorn to `gthread` with one worker and four threads to improve
concurrent request handling.

The precise underlying cause of the earlier HTTP responsiveness failures was
not conclusively established. The Gunicorn change was introduced as a targeted
stability improvement.

The change passed automated testing and was deployed through the existing
CI/CD workflow.

The following short concurrency check was performed against the updated
application:

```bash
seq 0 39 | xargs -P 4 -I '{}' \
  curl --noproxy '*' --max-time 10 -fsS \
  -o /dev/null \
  -w 'Sample {}: HTTP %{http_code}, %{time_total}s\n' \
  'http://127.0.0.1:8081/api/predict/{}'
```

### Recorded validation results

| Verification | Result |
| --- | --- |
| Kubeflow pipeline tasks | 5/5 completed |
| Model accuracy | 96.11% |
| Automated application tests | 7/7 passed |
| ML artifact SHA256 checks | 2/2 passed |
| Final application CI jobs | 3/3 successful |
| Kubernetes Pod replacement | Successful |
| Argo CD replica drift correction | Successful |
| Concurrent HTTP prediction requests | 40/40 returned HTTP 200 |
| Maximum concurrent requests in the check | 4 |
| Observed response time | Approximately 149–271 ms |
| Container restarts after the Gunicorn improvement | 0 at the 40-minute follow-up |
| Application Pod status | 1/1 Running |
| Argo CD status | Healthy / Synced |

These results were recorded in the local lab environment on December 6, 2026.

The short concurrency check and the subsequent 40-minute observation support
the improved application's initial stability. They do not constitute a
long-term load test or proof of production readiness.

## Scope and limitations

This project intentionally uses a single-node local cluster, reduced Kubeflow,
Non-HA Argo CD, local port-forwards, the default AppProject, and manually
approved ML artifacts.

There is no Continuous Training, automatic metric gate, automatic model
promotion, production web authentication, or mandatory branch protection.

With pruning disabled, resources removed from Git need deliberate cleanup.
The web service depends on both bundled model and test-data files.

The node image and Kubeflow revision are pinned. The Python base image tag,
major-version Action references, runner image, and some transitive Python
dependencies remain mutable; rebuilds are not guaranteed to be byte-identical.

Potential future improvements include:

- Automated model export, approval, and promotion.
- Continuous Training and model quality gates.
- Container-level smoke and concurrency regression tests.
- Longer stability and load testing.
- Protected branches and mandatory pull request checks.
- Tighter dependency, Action, and container image pinning.
- Restricted Argo CD AppProjects and production access controls.
- Enhanced artifact provenance, monitoring, and alerting.
- High-availability infrastructure and backup strategies.

These are possible extensions, not implemented features.

The current implementation focuses on demonstrating the complete local ML
pipeline and GitOps application delivery lifecycle without unnecessary
production infrastructure complexity.

## References

- [Kubeflow configuration and upstream revision](infrastructure/kubeflow/README.md)
- [Artifact provenance and SHA256 verification](artifacts/README.md)
- [Kubeflow Community Distribution](https://github.com/kubeflow/community-distribution)
- [Kubeflow Pipelines documentation](https://www.kubeflow.org/docs/components/pipelines/)
- [scikit-learn Digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
- [Kind documentation](https://kind.sigs.k8s.io/)
- [Kubernetes documentation](https://kubernetes.io/docs/)
- [Argo CD v3.6.4](https://github.com/argoproj/argo-cd/releases/tag/v3.6.4)
- [Argo CD automated sync and self-healing](https://argo-cd.readthedocs.io/en/release-3.6/user-guide/auto_sync/)
- [GitHub: triggering workflows](https://docs.github.com/en/actions/how-tos/writing-workflows/choosing-when-your-workflow-runs/triggering-a-workflow)
- [Gunicorn documentation](https://docs.gunicorn.org/)
