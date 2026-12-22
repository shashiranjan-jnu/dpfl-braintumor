"""Results freeze manifest (Step 4.3). CPU only.

    python scripts/freeze.py            # writes results/FROZEN_MANIFEST.{json,md}
    python scripts/freeze.py --check    # verifies every frozen file against its recorded hash

Lists every grid the paper reports with its run ids and how many are finished,
and every table, figure and audit summary with a SHA-256 hash, so that the
manuscript (Step 5.1) reads only frozen files and any later change is detected.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.run_audit import grid_ids  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTED_GRIDS = {
    "utility, central record and patient level": ["week03_central", "week04_unit_central", "week04_unit_central_ext"],
    "utility, FedAvg partitions": ["week03_fed_seeds_a", "week03_fed_seeds_b", "week04_unit_fed", "week04_udir_seeds"],
    "local-only baselines": ["week03_local"],
    "H5 client count": ["week05_client_count", "week05_client_count_lr"],
    "FedProx and SCAFFOLD": ["week06_select_fedprox", "week06_select_fedprox_ext", "week06_scaffold_seeds_a",
                             "week06_scaffold_size"],
    "weight-noise comparator": ["week07_wn_select", "week07_wn_seeds"],
    "LiRA shadows": ["week07_lira_shadows", "week07_wn_shadows"],
    "learning-rate selection (seed 0)": ["week03_select_fed", "week04_select_udir", "week04_select_unit"],
}
# Phase 7 (v2, D89): the grids the rewritten paper reports, in addition to the v1 grids above.
PHASE7_GRIDS = {
    "7.4 slice cap and patient sampling, k_max 32 (seed 0 lr check and seeds 1 to 5)": [
        "week14_slicecap", "week15_slicecap_lr", "week15_slicecap_lr_b", "week15_slicecap_lr_seeds",
        "week17_slicecap_lr_all", "week17_slicecap_lr_all_seeds"],
    "central configurations at the selected learning rate (D75, D83)": ["week16_central_lr", "week16_central_lr_seeds"],
    "7.6 audits": ["week19_canary", "week19_patient16_targets", "week19_patient16_shadows", "week19_m2_targets",
                   "week19_m2_shadows"],
    "7.7 explanations": ["week20_xai_dp", "week20_xai_es", "week20_xai_frac"],
    "9 Grav++ aggregation (seed 0 pilot and seeds 1 to 5, D116, D119)": [
        "week26_gravpp_pilot", "week27_gravpp_seeds_a", "week27_gravpp_seeds_b"],
}
PHASE7_GLOBS = ["paper/supplement/tables/*.tex", "paper/supplement_full/tables/*.tex", "results/screen/*.csv", "results/screen/*.json", "results/screen/*.md", "results/screen/*.png",
                "results/screen/*.gz", "results/screen/recal_img/*", "results/units_img/*", "configs/protocol_v2.yaml",
                "configs/sigma_v2.csv", "data_manifest/kmax32_dropped_train.csv"]
FROZEN_GLOBS = ["results/tables/*", "figures/*.png", "figures/*.pdf", "figures/CAPTIONS.md",
                "figures/figure_data/*", "results/ncc/*", "results/audit/_baselines/*",
                "data_manifest/splits_v1.csv", "data_manifest/duplicates.csv", "data_manifest/hashes.csv"]


def sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build(version: str = "v1") -> dict:
    grids = {}
    groups = dict(REPORTED_GRIDS, **PHASE7_GRIDS) if version.startswith("v2") else REPORTED_GRIDS
    for group, names in groups.items():
        for g in names:
            if not os.path.exists(os.path.join(ROOT, "configs", "grids", f"{g}.yaml")):
                continue
            ids = grid_ids([g])
            done = [r for r in ids if os.path.exists(os.path.join(ROOT, "results", "runs", r, "metrics.json"))]
            grids[g] = {"group": group, "n_runs": len(ids), "n_finished": len(done), "run_ids": ids}
    files = {}
    for pat in FROZEN_GLOBS + (PHASE7_GLOBS if version.startswith("v2") else []):
        for p in sorted(glob.glob(os.path.join(ROOT, pat))):
            if os.path.isfile(p):
                files[os.path.relpath(p, ROOT)] = sha(p)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    test = ("clean, 747 images (D51); full 813 in the supplement" if version == "v1" else
            "primary, 602 images (no screened match up to L4 at per-image thresholds and no Figshare id stem crossing "
            "splits, D81, D82); v1 clean set (747) and clean_L4 (741) as sensitivities")
    return {"version": version, "frozen_from_commit": commit, "test_set": test, "grids": grids, "files": files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--version", choices=["v1", "v2", "v2.1", "v2.2", "v2.3", "v2.4", "v2.5", "v2.6", "v2.7", "v2.8", "v2.9"], default="v1",
                    help="v1 keeps FROZEN_MANIFEST.json; v2 writes FROZEN_MANIFEST_v2.json with the Phase 7 grids; v2.1 adds the "
                         "Phase 7 figures and the selection epsilon table (D91) in FROZEN_MANIFEST_v2.1.json; v2.2 adds the primary-set rescoring "
                         "of D95; v2.4 regenerates the supplement tables and Phase 7 figures with neutral labels (D113); v2.5 corrects the rate labels of two supplement tables (D114); v2.6 adds the Grav++ grids and tables (D123); v2.7 relabels level L0 of the screening table as pixel-identical (D133), sorts the per-class table (D145) and folds the uniform SCAFFOLD column into the primary SCAFFOLD table (D146); v2.8 regenerates the supplement tables with one-line captions and their notes as text before each table (D153); v2.9 keeps five supplement tables for the article and moves the full set unchanged to paper/supplement_full (D160)")
    a = ap.parse_args()
    suffix = "" if a.version == "v1" else f"_{a.version}"
    path = os.path.join(ROOT, "results", f"FROZEN_MANIFEST{suffix}.json")
    if a.check:
        m = json.load(open(path))
        bad = [f for f, h in m["files"].items() if not os.path.exists(os.path.join(ROOT, f))
               or sha(os.path.join(ROOT, f)) != h]
        print(f"{len(m['files'])} frozen files, {len(bad)} changed or missing")
        for f in bad:
            print("  changed:", f)
        sys.exit(1 if bad else 0)
    m = build(a.version)
    json.dump(m, open(path, "w"), indent=1)
    lines = ["# Results freeze manifest", "",
             f"Built from commit {m['frozen_from_commit'][:10]}. Test set: {m['test_set']}. "
             f"Verify with `python scripts/freeze.py --check{'' if a.version == 'v1' else f' --version {a.version}'}`.", "",
             "| Group | Grid | Runs | Finished |", "|---|---|---|---|"]
    for g, v in m["grids"].items():
        lines.append(f"| {v['group']} | {g} | {v['n_runs']} | {v['n_finished']} |")
    tot = sum(v["n_runs"] for v in m["grids"].values())
    fin = sum(v["n_finished"] for v in m["grids"].values())
    lines += ["", f"Total {tot} runs, {fin} finished. {len(m['files'])} files hashed (tables, figures, figure data, "
              "NCC results, probe baselines, split and duplicate manifests)."]
    open(os.path.join(ROOT, "results", f"FROZEN_MANIFEST{suffix}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
