# Kubeflow Configuration

This project uses a reduced Kubeflow Community Distribution installation.

## Upstream

- Repository: https://github.com/kubeflow/community-distribution
- Release: 26.03.1
- Revision: see upstream-revision.txt

## Configuration

The adapted kustomization.yaml retains Kubeflow Pipelines,
Dashboard, authentication, and required shared services.

Unused ML components are disabled to reduce resource consumption.

To reproduce the configuration, check out the upstream revision
and copy this kustomization.yaml into example-digits/kustomization.yaml
inside the upstream repository.

The relative resource paths require the original upstream directory structure.
Do not apply this file directly from the current directory.
