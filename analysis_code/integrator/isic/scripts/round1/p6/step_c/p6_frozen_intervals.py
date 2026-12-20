"""Reuse the original HAM group map and the frozen, paired bootstrap."""

import re


def load_groups(group_dir, group_receipt, j2_pin, cache_pin, order_pin, n,
                read_pinned, pinned, require, np):
    source = read_pinned(group_dir / "GROUP_MAP_RECEIPT.json", group_receipt, "group_receipt")
    require(set(source) == {"authority_sha256", "group_map_sha256", "ordered_id_sha256",
                            "j2_receipt_sha256", "cache_receipt_sha256"}
            and source["j2_receipt_sha256"] == j2_pin
            and source["cache_receipt_sha256"] == cache_pin
            and source["ordered_id_sha256"] == order_pin
            and isinstance(source["authority_sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", source["authority_sha256"]), "group_receipt_binding")
    groups = np.load(pinned(group_dir / "GROUPS.npy", source["group_map_sha256"], "group_map"),
                     allow_pickle=False)
    require(groups.shape == (n,) and groups.dtype.kind == "U" and np.all(groups != ""), "group_map_order")
    return groups


def frozen_intervals(groups, masks, settings, outcomes, points, ham, analysis, flag, require, np):
    # The same subset bootstraps serve both cells, as in the original runner.
    bs = ham.bootstraps(groups, masks, settings)
    cells = {}
    for cell, point_record in points.items():
        flag.check()
        estimate, decision = outcomes[cell]
        values = {}
        for cohort, mask in masks.items():
            flag.check()
            lhs, rhs = estimate[mask], decision[mask]
            rows = np.ones(len(lhs), dtype=bool)
            reports = {"fidelity": {"value": None}, "balanced-fidelity": {"value": None}}
            if rows.any():
                reports["fidelity"] = analysis.stat_ci(bs[cohort], rows, lambda j: float(np.mean(lhs[j] == rhs[j])))
                reports["balanced-fidelity"] = analysis.stat_ci(
                    bs[cohort], rows, lambda j: analysis.balanced_fidelity(lhs[j], rhs[j]))
            for key, report in reports.items():
                require(report["value"] == point_record["subsets"][cohort][key]["value"], "interval_point_identity")
            values[cohort] = reports
        cells[cell] = {"subsets": values}
    return cells
