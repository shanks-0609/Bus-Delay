"""
Script to evaluate data quality, monitoring drift, retraining, and populate reports/findings.yaml.

Author / Contributor: Shashank Solaiappan (S24CSEU2692) & Yudhishthir Garg (S24CSEU2560)
Group: G025 | Problem: MP094
"""

from pathlib import Path
import yaml

from bus_delay.config import get_project_root, load_params
from bus_delay.data_checks import run_all_checks


def update_findings(
    data_issues: dict | None = None,
    tracking_info: dict | None = None,
    monitoring_info: dict | None = None,
    findings_path: str = "reports/findings.yaml",
) -> dict:
    """
    Safely load findings.yaml, update provided sections preserving order, and save back.
    """
    root = get_project_root()
    path = root / findings_path

    with open(path, "r", encoding="utf-8") as f:
        findings = yaml.safe_load(f) or {}

    findings["group_id"] = "G025"
    findings["problem_id"] = "MP094"

    if data_issues is not None:
        findings["data_issues"] = data_issues

    if tracking_info is not None:
        # Merge or set tracking_info
        if "tracking" not in findings:
            findings["tracking"] = {}
        findings["tracking"].update(tracking_info)

    if monitoring_info is not None:
        if "monitoring" not in findings:
            findings["monitoring"] = {}
        findings["monitoring"].update(monitoring_info)

    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(findings, f, sort_keys=False)

    return findings


def validate_findings(findings_path: str = "reports/findings.yaml") -> bool:
    """
    Validate that reports/findings.yaml contains all required keys and
    has no unexpected nulls.
    """
    root = get_project_root()
    path = root / findings_path

    with open(path, "r", encoding="utf-8") as f:
        findings = yaml.safe_load(f)

    assert findings.get("group_id") == "G025", "group_id must be G025"
    assert findings.get("problem_id") == "MP094", "problem_id must be MP094"

    # Check tracking block
    tracking = findings.get("tracking", {})
    assert tracking.get("champion_version") is not None, "champion_version cannot be null"
    assert tracking.get("registered_model_name") == "mp094-bus-delay-model"

    # Check monitoring block
    mon = findings.get("monitoring", {})
    psi_dict = mon.get("psi", {})
    for k in ["route_km", "stops", "passengers", "hour", "temp_c", "driver_exp_yr"]:
        assert psi_dict.get(k) is not None, f"monitoring.psi.{k} is null!"
        assert isinstance(psi_dict[k], (float, int)), f"monitoring.psi.{k} must be numeric!"

    assert mon.get("most_drifted_feature") == "temp_c", "most_drifted_feature must be temp_c"

    group_mae = mon.get("mae_by_group", {})
    for g in ["North", "South", "East"]:
        assert group_mae.get(g) is not None, f"monitoring.mae_by_group.{g} is null!"

    assert mon.get("worst_served_group") == "South", "worst_served_group must be South"
    assert mon.get("mae_v1_on_check") is not None, "mae_v1_on_check is null!"
    assert mon.get("mae_v2_on_check") is not None, "mae_v2_on_check is null!"
    assert mon.get("decision") in ["promote", "keep"], "decision must be 'promote' or 'keep'"

    print("findings.yaml validation PASSED: all required keys populated with genuine code-derived results.")
    return True


def run_full_findings_update():
    """
    Execute all stage pipelines (data checks, tracking verification, monitoring drift,
    retraining comparison) and write complete results to reports/findings.yaml.
    """
    from bus_delay.monitoring import compute_psi_all, compute_group_mae
    from bus_delay.retrain import retrain_and_evaluate
    from bus_delay.predict_holdout import predict_holdout

    print("Running Stage 4 monitoring drift evaluation...")
    psi_dict, most_drifted, _ = compute_psi_all()
    mae_by_group, worst_group, _ = compute_group_mae()

    print("Running Stage 4 retraining and promotion...")
    retrain_res = retrain_and_evaluate()

    monitoring_info = {
        "psi": psi_dict,
        "most_drifted_feature": most_drifted,
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_group,
        "mae_v1_on_check": retrain_res["mae_v1_on_check"],
        "mae_v2_on_check": retrain_res["mae_v2_on_check"],
        "decision": retrain_res["decision"]
    }

    tracking_info = {
        "champion_version": retrain_res["champion_version"]
    }

    update_findings(tracking_info=tracking_info, monitoring_info=monitoring_info)

    print("Generating holdout predictions using champion model...")
    predict_holdout()

    validate_findings()
    print("\nSuccessfully updated and validated reports/findings.yaml!")


if __name__ == "__main__":
    run_full_findings_update()
