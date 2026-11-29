"""
Unit tests validating Kubernetes manifests against specifications.

Author / Contributor: Pranjal Raj (S24CSEU2546)
Stage: Stage 3
"""

from pathlib import Path
import yaml
import pytest


@pytest.fixture
def k8s_manifests():
    root = Path(__file__).resolve().parent.parent
    deploy_path = root / "k8s" / "deployment.yaml"
    svc_path = root / "k8s" / "service.yaml"
    
    with open(deploy_path, "r", encoding="utf-8") as f:
        deploy = yaml.safe_load(f)
    with open(svc_path, "r", encoding="utf-8") as f:
        svc = yaml.safe_load(f)
        
    return deploy, svc


def test_deployment_spec(k8s_manifests):
    deploy, _ = k8s_manifests
    
    # Metadata and replica count
    assert deploy["metadata"]["name"] == "mp094-api"
    assert deploy["spec"]["replicas"] == 2
    
    # Selector equality
    selector_label = deploy["spec"]["selector"]["matchLabels"]["app"]
    template_label = deploy["spec"]["template"]["metadata"]["labels"]["app"]
    assert selector_label == "mp094-api"
    assert template_label == "mp094-api"
    
    # Container specifications
    container = deploy["spec"]["template"]["spec"]["containers"][0]
    assert container["name"] == "mp094-api"
    assert container["image"] == "mp094-api:1.0"
    assert container["imagePullPolicy"] == "IfNotPresent"
    assert container["ports"][0]["containerPort"] == 8000
    
    # Health Probes
    readiness = container["readinessProbe"]
    liveness = container["livenessProbe"]
    
    assert readiness["httpGet"]["path"] == "/health"
    assert readiness["httpGet"]["port"] == 8000
    assert liveness["httpGet"]["path"] == "/health"
    assert liveness["httpGet"]["port"] == 8000
    
    # Critical requirement: liveness initialDelaySeconds must be longer than readiness
    assert liveness["initialDelaySeconds"] > readiness["initialDelaySeconds"]


def test_service_spec(k8s_manifests):
    deploy, svc = k8s_manifests
    
    assert svc["metadata"]["name"] == "mp094-svc"
    assert svc["spec"]["type"] in ["ClusterIP", "NodePort"]
    
    # Service selector matches Deployment template labels
    svc_selector = svc["spec"]["selector"]["app"]
    deploy_label = deploy["spec"]["template"]["metadata"]["labels"]["app"]
    assert svc_selector == deploy_label
    
    # Port configuration
    port_cfg = svc["spec"]["ports"][0]
    assert port_cfg["port"] == 80
    assert port_cfg["targetPort"] == 8000
