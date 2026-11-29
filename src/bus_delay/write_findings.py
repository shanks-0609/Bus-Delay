"""
Script to evaluate data quality and populate reports/findings.yaml.

Author / Contributor: Shashank Solaiappan (S24CSEU2692)
Group: G025 | Problem: MP094
"""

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
        findings["tracking"] = tracking_info

    if monitoring_info is not None:
        findings["monitoring"] = monitoring_info

    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(findings, f, sort_keys=False)

    return findings


def main():
    params = load_params()
    train_path = params["raw_data"]["train_path"]
    later_path = params["raw_data"]["later_path"]
    holdout_path = params["raw_data"]["holdout_path"]

    print("Executing all data checks on raw data...")
    issues = run_all_checks(train_path, later_path, holdout_path)

    print("\nAudited Data Issues:")
    for k, v in issues.items():
        print(f"  {k}: {v}")

    update_findings(data_issues=issues)
    print("\nSuccessfully updated reports/findings.yaml!")


if __name__ == "__main__":
    main()
