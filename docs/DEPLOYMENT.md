# Deployment Guide: Heart Disease Prediction API

This guide deploys the Dockerized API to a local Kubernetes cluster and verifies its endpoints.
Docker Desktop's built-in Kubernetes is the simplest option on Windows. Minikube works too.

## 1. Prerequisites

- Docker Desktop with **Kubernetes enabled** (Settings → Kubernetes → Enable Kubernetes),
  or Minikube installed
- `kubectl` (bundled with Docker Desktop)
- The trained model: `models\final\heart_disease_pipeline.joblib` must exist.
  Run `train_final_model.py` first if it does not.
- PowerShell in the project folder

Check the cluster:

```powershell
kubectl config current-context   # docker-desktop, or minikube
kubectl get nodes                # one node, STATUS Ready
```

## 2. Deploy

One command builds the image, applies the manifests, waits for rollout, and runs the checks:

```powershell
.\scripts\deploy_local.ps1
```

Or step by step:

```powershell
docker build -t heart-disease-api:1.0.0 .
# Minikube only: kubectl config use-context minikube; minikube image load heart-disease-api:1.0.0
kubectl apply -f k8s\deployment.yaml
kubectl rollout status deployment/heart-disease-api
kubectl get pods -l app=heart-disease-api -o wide
kubectl get svc heart-disease-api-lb
```

The Deployment runs 2 replicas. Each pod has readiness and liveness probes on `/health`, and it runs as a non-root user with a read-only root filesystem.

### Exposure options

| Option | Manifest | Access |
|---|---|---|
| LoadBalancer (default) | `heart-disease-api-lb` in `k8s/deployment.yaml` | `http://localhost` |
| Ingress | `k8s/ingress.yaml` (needs the ingress-nginx controller) | `curl -H "Host: heart.local" http://localhost/health` |

Use one option at a time, because both need port 80 on localhost. Switching to Ingress means
applying `k8s/ingress.yaml`, then running `kubectl delete svc heart-disease-api-lb`. (Note: the
Ingress controller itself is a LoadBalancer on Docker Desktop.)

**Minikube:** run `minikube tunnel` in a separate window. Keep that window open while you test.

Port fallback, if port 80 is taken:

```powershell
kubectl port-forward svc/heart-disease-api 8080:80
# then use http://localhost:8080 in the checks below
```

## 3. Verify

Run the endpoint checks against the running service:

```powershell
python scripts\verify_endpoints.py --base-url http://localhost --log logs\verify.log
```

Manual checks:

```powershell
curl.exe http://localhost/health
curl.exe -X POST http://localhost/predict -H "Content-Type: application/json" -d "@sample_request.json"
curl.exe -X POST http://localhost/predict -H "Content-Type: application/json" -d "{\"age\": 200}"   # expect 422
```

Then open `http://localhost/docs` in a browser and send a request from the Swagger UI.

Expected results:

- `/health` returns `"status": "ok"` and `"model_loaded": true`
- `/predict` returns `prediction`, `label`, `confidence` (0.5 to 1.0), `probability_disease`, `threshold`, `model_version`
- The invalid request returns HTTP 422
- `verify_endpoints.py` reports all checks passed

## 4. Screenshots for the report

Capture these, in this order. Each one shows a stage of the deployment.

1. **Cluster ready:** output of `kubectl get nodes` and `kubectl config current-context`
2. **Image built:** the tail of the `docker build` output, plus `docker images heart-disease-api`
3. **Rollout complete:** `kubectl rollout status` ending in "successfully rolled out"
4. **Pods running:** `kubectl get pods -l app=heart-disease-api -o wide` with both pods `1/1 Running`
5. **Services:** `kubectl get svc` showing `heart-disease-api-lb` with an external address
6. **Health response:** `curl.exe http://localhost/health` output
7. **Prediction response:** the `/predict` response for `sample_request.json`
8. **Validation:** the 422 response for the invalid request
9. **Swagger UI:** `http://localhost/docs` with a successful "Try it out" request
10. **Verification passed:** the console output of `verify_endpoints.py` showing all checks passed
11. **Optional, for scale:** `kubectl scale deployment/heart-disease-api --replicas=3`, then `kubectl get pods`

To capture the terminal, use Windows Snipping Tool (Win+Shift+S) or Windows Terminal's copy-as-image option. Keep the command and its output in the same screenshot.

Add the screenshots to the report, along with the verification log in `logs\verify_*.log`.

## 5. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `ErrImageNeverPull` / `ImagePullBackOff` | The image is not in the cluster's Docker. Rebuild it, or on Minikube run `minikube image load heart-disease-api:1.0.0`. |
| Pods `CrashLoopBackOff` with "Model file not found" | `models\final\` was not in the image. Run `train_final_model.py`, then rebuild. |
| Pods `Running` but `0/1 Ready` | The readiness probe is failing. Check `kubectl describe pod <name>` and `kubectl logs <name>`. |
| LoadBalancer `EXTERNAL-IP` stuck at `<pending>` | Docker Desktop: restart Kubernetes. Minikube: start `minikube tunnel`. |
| `Connection refused` on localhost | The LoadBalancer is not bound. Use the port-forward fallback. |
| Ingress returns 404 | Check the Host header, `kubectl get ingress`, and that the ingress-nginx controller pods are running. |

Useful commands:

```powershell
kubectl describe deployment heart-disease-api
kubectl logs deployment/heart-disease-api --tail=50
kubectl get events --sort-by=.lastTimestamp
```

## 6. Cleanup

```powershell
kubectl delete -f k8s\deployment.yaml
kubectl delete -f k8s\ingress.yaml   # only if applied
```

## 7. Managed cloud clusters (GKE, EKS, AKS)

The same manifests work on a managed cluster with three changes:

1. Push the image to a registry the cluster can pull from, for example Artifact Registry (GKE), ECR (EKS), or ACR (AKS). Tag it with the registry path, and set that path as `image:` in `k8s/deployment.yaml`.
2. Set `imagePullPolicy: Always`, or keep `IfNotPresent` with the version tag.
3. The LoadBalancer service gets a public IP from the cloud provider automatically. For an Ingress, install an ingress controller (or use the provider's managed one) and add TLS.

I haven't deployed to a cloud cluster, so treat these steps as a plan, not a tested procedure.

## 8. What was not verified here

This guide and the manifests were written without access to a running cluster, so they have not been tested. The first deployment may need small fixes. If something fails, `kubectl describe` and `kubectl logs` will show the cause, and the troubleshooting table covers the common cases.
