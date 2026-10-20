# Build, deploy and verify the Heart Disease API on local Kubernetes.
#
# Works with Docker Desktop Kubernetes or Minikube. Run from the project root:
#   .\scripts\deploy_local.ps1
#   .\scripts\deploy_local.ps1 -Ingress      # also apply the Ingress (needs ingress-nginx)
#
# Minikube only: the LoadBalancer service needs "minikube tunnel" running in another
# window before verification can reach localhost.

param(
    [string]$Image = "heart-disease-api:1.0.0",
    [string]$BaseUrl = "http://localhost",
    [switch]$Ingress
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

New-Item -ItemType Directory -Force -Path logs | Out-Null
$transcript = Join-Path $root "logs\deploy_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
Start-Transcript -Path $transcript | Out-Null

function Assert-Ok([string]$step) {
    if ($LASTEXITCODE -ne 0) { throw "$step failed (exit code $LASTEXITCODE)" }
}

try {
    $context = kubectl config current-context
    Assert-Ok "Reading kubectl context"
    Write-Host "Kubernetes context: $context"

    kubectl cluster-info | Out-Null
    Assert-Ok "Connecting to the cluster (is Kubernetes enabled in Docker Desktop?)"

    Write-Host "`n== Building image $Image =="
    docker build -t $Image .
    Assert-Ok "docker build"

    if ($context -eq "minikube") {
        Write-Host "`n== Loading image into Minikube =="
        minikube image load $Image
        Assert-Ok "minikube image load"
    }

    Write-Host "`n== Applying manifests =="
    kubectl apply -f k8s/deployment.yaml
    Assert-Ok "kubectl apply (deployment)"
    if ($Ingress) {
        kubectl apply -f k8s/ingress.yaml
        Assert-Ok "kubectl apply (ingress)"
    }

    Write-Host "`n== Waiting for rollout =="
    kubectl rollout status deployment/heart-disease-api --timeout=180s
    Assert-Ok "rollout"

    Write-Host "`n== Cluster state =="
    kubectl get pods -l app=heart-disease-api -o wide
    kubectl get svc heart-disease-api heart-disease-api-lb
    if ($Ingress) { kubectl get ingress heart-disease-api }

    Write-Host "`n== Verifying endpoints at $BaseUrl =="
    $verifyLog = Join-Path $root "logs\verify_$(Get-Date -Format 'yyyyMMdd_HHmmss').log"
    python scripts/verify_endpoints.py --base-url $BaseUrl --log $verifyLog
    if ($LASTEXITCODE -ne 0) { throw "Endpoint verification failed. See $verifyLog" }

    Write-Host "`nDeployment verified. Logs: $transcript"
}
finally {
    Stop-Transcript | Out-Null
}
