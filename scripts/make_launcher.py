"""Generate a Kaggle launcher notebook for a code tag and a list of grids.

    python scripts/make_launcher.py --name 05-step2-diag --ref v0.2-rc2 \
        --grids week02_diag_central week02_diag_fed --title "Step 2.4 utility diagnostics"

Every launcher has the same five cells: setup, tests, smoke run, grids on two
GPUs, summary tables. Only the tag and the grid list differ, so each step's
notebook is reproducible from this script.

    python scripts/make_launcher.py --kind audit --name 14-audit --ref v0.5-audit \
        --grids week03_central ... --xai-grids week03_central ...

builds a Phase 4 audit notebook instead: setup with a checkpoint check, tests,
scripts/run_audit.py on two GPUs over checkpoints of earlier launchers attached
as inputs, and the audit summary. No training happens in it.
"""
from __future__ import annotations

import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SETUP = r'''
import os, sys, glob, json, shutil, subprocess, datetime
from kaggle_secrets import UserSecretsClient

USER, EMAIL, REPO = "shashiranjan-jnu", "shashi17_scs@jnu.ac.in", "dpfl-braintumor"
CODE_REF = "{ref}"                 # tag of the code to run
GRIDS = {grids}
token = UserSecretsClient().get_secret("kaggle_dpfl-braintumor")
os.environ["GIT_PUSH_URL"] = f"https://{{token}}@github.com/{{USER}}/{{REPO}}.git"
CLEAN = f"https://github.com/{{USER}}/{{REPO}}.git"
CODE, RES = "/tmp/code", "/tmp/results"
TODAY = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")

def run(cmd, cwd=None, check=True, env=None):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env)
    out = (r.stdout + r.stderr).replace(token, "***")
    if check and r.returncode != 0:
        raise RuntimeError(out[-3000:])
    return out

for d in (CODE, RES):
    shutil.rmtree(d, ignore_errors=True)
    run(["git", "clone", "-q", os.environ["GIT_PUSH_URL"], d])
    run(["git", "remote", "set-url", "origin", CLEAN], cwd=d)
run(["git", "checkout", "-q", CODE_REF], cwd=CODE)
run(["git", "config", "user.name", USER], cwd=RES)
run(["git", "config", "user.email", EMAIL], cwd=RES)
COMMIT = run(["git", "rev-parse", "HEAD"], cwd=CODE).strip()
print(run([sys.executable, "-m", "pip", "install", "-q", "-r", f"{{CODE}}/requirements.txt"])[-500:])

hits = glob.glob("/kaggle/input/**/brain_mri_curated_v1.npz", recursive=True)
if not hits:
    raise SystemExit("Dataset not attached. In the right panel use Add Input, Your Datasets, "
                     "brain-mri-curated-v1, wait for it to mount, then rerun this cell.")
DATA = os.path.dirname(hits[0])
import torch
print("code", CODE_REF, COMMIT[:10], "| data", DATA)
print("torch", torch.__version__, "| GPUs", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
'''

TESTS = r'''
# Test suite on the Kaggle image, report pushed to results/tests/.
sys.path.insert(0, CODE)
from scripts.run_grid import push_run
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests", "-p", "no:cacheprovider"],
                   cwd=CODE, capture_output=True, text=True)
report = f"date {TODAY}\ncode {CODE_REF} {COMMIT}\ntorch {torch.__version__}\nreturncode {r.returncode}\n\n" + r.stdout[-6000:]
print(report[-2500:])
os.makedirs(f"{RES}/results/tests", exist_ok=True)
STAMP = datetime.datetime.now(datetime.timezone.utc).strftime("%H%M%S")   # unique per launcher, so parallel launchers never collide
open(f"{RES}/results/tests/{TODAY}_{STAMP}_{CODE_REF}_pytest.txt", "w").write(report)
print("push", push_run(RES, "results/tests", f"Test report {CODE_REF}"))
assert r.returncode == 0, "Tests failed, stop here and report"
'''

SMOKE = r'''
# Smoke run on real data, two rounds with DP at epsilon 8.
out = run([sys.executable, "-m", "src.run", "--config", "configs/experiments/smoke.yaml",
           "--data-dir", DATA, "--out", "/tmp/smoke_runs"], cwd=CODE)
print(out[-800:])
'''

GRID = r'''
# Grids, one process per GPU, each runs its shard of every grid in order.
os.makedirs("/kaggle/working/logs", exist_ok=True)
procs = []
for shard in (0, 1):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard))
    script = " && ".join(
        f"{sys.executable} scripts/run_grid.py --grid configs/grids/{g}.yaml --data-dir {DATA} "
        f"--results-repo {RES} --shard {shard} --nshards 2 --push --ckpt-dir /kaggle/working/checkpoints"
        for g in GRIDS)
    log = open(f"/kaggle/working/logs/shard{shard}.log", "w")
    procs.append(subprocess.Popen(["bash", "-c", script], cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT))
codes = [p.wait() for p in procs]
print("exit codes", codes)
for shard in (0, 1):
    print(f"----- shard {shard} tail")
    print(open(f"/kaggle/working/logs/shard{shard}.log").read().replace(token, "***")[-1500:])
'''

SUMMARY = r'''
# Summary tables, pushed to results/tables/.
for g in GRIDS:
    print(f"===== {g}")
    print(run([sys.executable, "scripts/aggregate.py", "--runs", f"{RES}/results/runs",
               "--grid", f"configs/grids/{g}.yaml", "--out", f"{RES}/results/tables/{g}.csv"], cwd=CODE))
print("push", push_run(RES, "results/tables", f"Summary tables {CODE_REF}"))
'''


CKPT_CHECK = r'''
# Checkpoints come from earlier launchers' outputs attached as inputs (Add Input, Notebook Output).
XAI_GRIDS = {xai}
pts = glob.glob("/kaggle/input/**/checkpoints/*.pt", recursive=True)
by_dir = {{}}
for p in pts:
    by_dir.setdefault(p.split("/checkpoints/")[0], []).append(p)
for d, v in sorted(by_dir.items()):
    print(f"{{len(v):4d}} checkpoints in {{d}}")
if not pts:
    raise SystemExit("No checkpoints found. Add Input, Notebook Output, and attach the outputs of "
                     "{needs}, then rerun this cell.")
'''

AUDIT = r'''
# Audit on two GPUs, each process takes every second run of the listed grids.
os.makedirs("/kaggle/working/logs", exist_ok=True)
procs = []
for shard in (0, 1):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard))
    cmd = ([sys.executable, "scripts/run_audit.py", "--grids", *GRIDS, "--xai-grids", *XAI_GRIDS,
            "--data-dir", DATA, "--ckpt-root", "/kaggle/input", "--results-repo", RES,
            "--shard", str(shard), "--nshards", "2", "--push"])
    log = open(f"/kaggle/working/logs/audit_shard{shard}.log", "w")
    procs.append(subprocess.Popen(cmd, cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT))
codes = [p.wait() for p in procs]
print("exit codes", codes)
for shard in (0, 1):
    print(f"----- shard {shard} tail")
    print(open(f"/kaggle/working/logs/audit_shard{shard}.log").read().replace(token, "***")[-2000:])
'''

AUDIT_SUMMARY = r'''
# Audit summary over seeds, pushed to results/tables/.
# no git pull here: origin is the token-free URL, and every audit push already rebased RES
print(run([sys.executable, "scripts/summarise_audit.py", "--results", f"{RES}/results", "--grids", *GRIDS,
           "--out", f"{RES}/results/tables/{NAME}_audit_summary.csv",
           "--md", f"{RES}/results/tables/{NAME}_audit_summary.md"], cwd=CODE))
print("push", push_run(RES, "results/tables", f"Audit summary {CODE_REF}"))
'''


def build_audit(name: str, ref: str, grids: list[str], xai: list[str], needs: str, title: str,
                table: str = "week07") -> str:
    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": s.strip("\n")}
    intro = (f"# {name}, {title}\n\nSettings: **Accelerator GPU T4 x2**, **Internet On**, secret "
             "`kaggle_dpfl-braintumor` attached, input `brain-mri-curated-v1` added, and the outputs of "
             f"{needs} added through Add Input, Notebook Output.\n\n"
             f"Runs code tag `{ref}`. Audits saved checkpoints of grids {', '.join(grids)} "
             f"(membership inference and source probe), with explanations for {', '.join(xai)}. "
             "No training happens here. Results go to `results/audit/<run_id>/`.\n\n"
             "Generated by `scripts/make_launcher.py --kind audit`, edit that script rather than this notebook.")
    setup = SETUP.format(ref=ref, grids=json.dumps(grids)) + f"NAME = {json.dumps(table)}\n"
    cells = [{"cell_type": "markdown", "metadata": {}, "source": intro},
             code(setup + CKPT_CHECK.format(xai=json.dumps(xai), needs=needs)), code(TESTS),
             code(AUDIT), code(AUDIT_SUMMARY)]
    return _write(name, cells)


OLD_AUDIT = ["week03_central", "week04_unit_central", "week04_unit_central_ext", "week03_fed_seeds_a",
             "week03_fed_seeds_b", "week04_unit_fed"]
XAI_SET = ["week03_central", "week04_unit_central", "week04_unit_central_ext", "week03_fed_seeds_a"]

LIRA_SELECT = r'''
# Weight-noise sigma selection at seed 0 (5 runs), then the seeds and shadow grids by the fixed rule (D45).
os.makedirs("/kaggle/working/logs", exist_ok=True)
def shards(grids, tag):
    procs = []
    for shard in (0, 1):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard))
        script = " && ".join(
            f"{sys.executable} scripts/run_grid.py --grid configs/grids/{g}.yaml --data-dir {DATA} "
            f"--results-repo {RES} --shard {shard} --nshards 2 --push --ckpt-dir /kaggle/working/checkpoints"
            for g in grids)
        log = open(f"/kaggle/working/logs/{tag}_shard{shard}.log", "w")
        procs.append(subprocess.Popen(["bash", "-c", script], cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    print(tag, "exit codes", codes)
    for shard in (0, 1):
        print(f"----- {tag} shard {shard} tail")
        print(open(f"/kaggle/working/logs/{tag}_shard{shard}.log").read().replace(token, "***")[-1500:])

shards(["week07_wn_select"], "select")
print(run([sys.executable, "scripts/make_shadow_grid.py", "wn", "--results", f"{RES}/results", "--out", RES], cwd=CODE))
for g in ("week07_wn_seeds", "week07_wn_shadows"):
    shutil.copy(f"{RES}/configs/grids/{g}.yaml", f"{CODE}/configs/grids/{g}.yaml")
print("push", push_run(RES, "configs/grids", "Weight-noise grids from week07_wn_select"))
'''

LIRA_TRAIN = r'''
# Training: weight-noise seeds (5 per sigma), LiRA shadows (64), weight-noise shadows (16 per sigma).
# About 4.8 hours on two GPUs (DP shadows about 8 min each). Finished runs are skipped if this cell is rerun.
shards(["week07_wn_seeds", "week07_lira_shadows", "week07_wn_shadows"], "train")
'''

LIRA_AUDIT = r'''
# Audit: logits for every target and shadow, border analysis for the explanation set,
# loss attack and probe for the new targets, probe baselines once. No training.
AUDIT_TARGETS = OLD_AUDIT + ["week07_wn_select", "week07_wn_seeds"]
os.makedirs("/kaggle/working/logs", exist_ok=True)
procs = []
for shard in (0, 1):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(shard))
    common = ["--data-dir", DATA, "--ckpt-root", "/kaggle/input", "/kaggle/working/checkpoints",
              "--results-repo", RES, "--shard", str(shard), "--nshards", "2", "--push"]
    a = [sys.executable, "scripts/run_audit.py", "--grids", *AUDIT_TARGETS, "--xai-grids", *XAI_GRIDS,
         "--parts", "mia", "probe", "logits", "border", "--probe-baselines", *common]
    b = [sys.executable, "scripts/run_audit.py", "--grids", "week07_lira_shadows", "week07_wn_shadows",
         "--parts", "logits", *common]
    script = " ".join(map(shlex.quote, a)) + " && " + " ".join(map(shlex.quote, b))
    log = open(f"/kaggle/working/logs/audit_shard{shard}.log", "w")
    procs.append(subprocess.Popen(["bash", "-c", script], cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT))
codes = [p.wait() for p in procs]
print("exit codes", codes)
for shard in (0, 1):
    txt = open(f"/kaggle/working/logs/audit_shard{shard}.log").read().replace(token, "***")
    print(f"----- audit shard {shard}")
    print("\n".join(l for l in txt.splitlines() if "finished" in l or "missing" in l or "FAILED" in l or "baseline" in l))
'''

LIRA_SUMMARY = r'''
# Tables: weight-noise utility, stratified loss attack, LiRA, border and consistency. Pushed to results/tables/.
print(run([sys.executable, "scripts/summarise.py", "--runs", f"{RES}/results/runs",
           "--grids", "configs/grids/week07_wn_seeds.yaml", "--out", f"{RES}/results/tables/week07_wn_seeds_summary.csv",
           "--md", f"{RES}/results/tables/week07_wn_seeds_summary.md"], cwd=CODE))
print(run([sys.executable, "scripts/mia_tables.py", "--results", f"{RES}/results",
           "--out", f"{RES}/results/tables/week07"], cwd=CODE)[-6000:])
print(run([sys.executable, "scripts/xai_tables.py", "--results", f"{RES}/results",
           "--out", f"{RES}/results/tables/week07_xai_border"], cwd=CODE)[-4000:])
for t in ("pretrained", "random"):
    p = f"{RES}/results/audit/_baselines/probe_{t}.json"
    print("probe baseline", t, open(p).read() if os.path.exists(p) else "missing")
print("push", push_run(RES, "results/tables", f"Tables {CODE_REF}"))
'''


def build_lira(name: str, ref: str, title: str) -> str:
    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": s.strip("\n")}
    needs = "07-week3-core, 08-fed-seeds-a, 09-fed-seeds-b-unit and 10-unit-udir"
    intro = (f"# {name}, {title}\n\nSettings: **Accelerator GPU T4 x2**, **Internet On**, secret "
             "`kaggle_dpfl-braintumor` attached, input `brain-mri-curated-v1` added, and the outputs of "
             f"{needs} added through Add Input, Notebook Output.\n\n"
             f"Runs code tag `{ref}`. Trains the weight-noise comparator (5 selection runs, then seeds and "
             "shadows by a fixed rule) and 64 LiRA shadow models, then saves logits of every audited model, "
             "the skull-border analysis and probe baselines. About 5.5 hours on two GPUs.\n\n"
             "Generated by `scripts/make_launcher.py --kind lira`, edit that script rather than this notebook.")
    setup = (SETUP.format(ref=ref, grids=json.dumps(OLD_AUDIT)) + "import shlex\n"
             + f"OLD_AUDIT = {json.dumps(OLD_AUDIT)}\n")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": intro},
             code(setup + CKPT_CHECK.format(xai=json.dumps(XAI_SET), needs=needs)), code(TESTS),
             code(LIRA_SELECT), code(LIRA_TRAIN), code(LIRA_AUDIT), code(LIRA_SUMMARY)]
    return _write(name, cells)


RECOVER_AUDIT = LIRA_AUDIT.replace(' "--probe-baselines",', '').replace(
    "# loss attack and probe for the new targets, probe baselines once. No training.",
    "# loss attack and probe for the new targets. No training. Parts whose files are missing are redone (D47).")


def build_recover(name: str, ref: str, title: str) -> str:
    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": s.strip("\n")}
    needs = "07-week3-core, 08-fed-seeds-a, 09-fed-seeds-b-unit, 10-unit-udir and 15-lira-wn"
    intro = (f"# {name}, {title}\n\nSettings: **Accelerator GPU T4 x2**, **Internet On**, secret "
             "`kaggle_dpfl-braintumor` attached, input `brain-mri-curated-v1` added, and the outputs of "
             f"{needs} added through Add Input, Notebook Output.\n\n"
             f"Runs code tag `{ref}`. No training. Recomputes the logits of every audited and shadow model and "
             "the border analysis with saved Grad-CAM maps, which launcher 15 computed but could not push "
             "because .gitignore excluded .npz files (D47), then builds the LiRA, stratified-attack and border "
             "tables. About 40 minutes.\n\n"
             "Generated by `scripts/make_launcher.py --kind recover`, edit that script rather than this notebook.")
    setup = (SETUP.format(ref=ref, grids=json.dumps(OLD_AUDIT)) + "import shlex\n"
             + f"OLD_AUDIT = {json.dumps(OLD_AUDIT)}\n")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": intro},
             code(setup + CKPT_CHECK.format(xai=json.dumps(XAI_SET), needs=needs)), code(TESTS),
             code(RECOVER_AUDIT), code(LIRA_SUMMARY)]
    return _write(name, cells)


NCC_SETUP = r'''
import os, sys, glob, subprocess, datetime, shutil
from kaggle_secrets import UserSecretsClient

USER, EMAIL, REPO = "shashiranjan-jnu", "shashi17_scs@jnu.ac.in", "dpfl-braintumor"
CODE_REF = "{ref}"
token = UserSecretsClient().get_secret("kaggle_dpfl-braintumor")
os.environ["GIT_PUSH_URL"] = f"https://{{token}}@github.com/{{USER}}/{{REPO}}.git"
CLEAN = f"https://github.com/{{USER}}/{{REPO}}.git"
CODE, RES = "/tmp/code", "/tmp/results"

def run(cmd, cwd=None, check=True):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    out = (r.stdout + r.stderr).replace(token, "***")
    if check and r.returncode != 0:
        raise RuntimeError(out[-3000:])
    return out

for d in (CODE, RES):
    shutil.rmtree(d, ignore_errors=True)
    run(["git", "clone", "-q", os.environ["GIT_PUSH_URL"], d])
    run(["git", "remote", "set-url", "origin", CLEAN], cwd=d)
run(["git", "checkout", "-q", CODE_REF], cwd=CODE)
run(["git", "config", "user.name", USER], cwd=RES)
run(["git", "config", "user.email", EMAIL], cwd=RES)
sys.path.insert(0, CODE)
from scripts.run_grid import push_run

hits = glob.glob("/kaggle/input/**/brain_mri_curated_v1.npz", recursive=True)
if not hits:
    raise SystemExit("Attach the dataset brain-mri-curated-v1 through Add Input, then rerun this cell.")
DATA = os.path.dirname(hits[0])
mats = glob.glob("/kaggle/input/**/brainTumorDataPublic_*.zip", recursive=True) + \
       glob.glob("/kaggle/input/**/*.mat", recursive=True)
dirs = [r for r, _, _ in os.walk("/kaggle/input")
        if os.path.basename(r) in ("brain-tumor-classification-mri", "brain-tumor-detection")]
print("code", CODE_REF, run(["git", "rev-parse", "--short", "HEAD"], cwd=CODE).strip(), "| curated", DATA)
print("raw Figshare files found:", len(mats), "| raw folders found:", sorted({{os.path.basename(d) for d in dirs}}))
print("Part B needs Figshare zips or .mat files and both folders; Part A needs only the curated dataset.")
'''

NCC_A = r'''
# Part A: all pairs of the 3845 curated images, NCC on 64 x 64, plain and flipped. A few minutes on CPU.
print(run([sys.executable, "scripts/ncc_check.py", "curated", "--data-dir", DATA,
           "--out", f"{RES}/results/ncc"], cwd=CODE)[-6000:])
print("push", push_run(RES, "results/ncc", f"NCC check, curated set ({CODE_REF})"))
from IPython.display import Image, display
p = f"{RES}/results/ncc/top_cross_split_pairs.png"
if os.path.exists(p):
    display(Image(p))
'''

NCC_B = r'''
# Part B: every removed duplicate against the image it was merged into, rebuilt from the raw sources.
out = run([sys.executable, "scripts/ncc_check.py", "removed", "--raw-dirs", "/kaggle/input",
           "--out", f"{RES}/results/ncc"], cwd=CODE, check=False)
print(out[-6000:])
print("push", push_run(RES, "results/ncc", f"NCC check, removed duplicates ({CODE_REF})"))
'''


FIG_SETUP = NCC_SETUP.split("hits = glob.glob")[0] + r'''
print(run([sys.executable, "-m", "pip", "install", "-q", "-r", f"{{CODE}}/requirements.txt"])[-500:])  # opacus etc.
import torch
TODAY = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
COMMIT = run(["git", "rev-parse", "HEAD"], cwd=CODE).strip()
for f in ("results/ncc/curated_pairs_ncc090.csv", "results/tables/week05_h5_mechanism.csv",
          "configs/grids/week07_wn_seeds.yaml"):
    assert os.path.exists(f"{{RES}}/{{f}}"), f"missing {{f}} in the results repository"
n_logits = len(glob.glob(f"{{RES}}/results/audit/*/logits.npz"))
print("code", CODE_REF, run(["git", "rev-parse", "--short", "HEAD"], cwd=CODE).strip(), "| logits files", n_logits)
'''

FIG_TABLES = r'''
# Tables the figures read, recomputed from the run and audit files on GitHub (CPU, a few minutes).
R = f"{RES}/results"
T = f"{R}/tables"
print(run([sys.executable, "scripts/ncc_sensitivity.py", "--results", R, "--out", f"{T}/week07_ncc_sensitivity"], cwd=CODE)[-1500:])
print(run([sys.executable, "scripts/mia_tables.py", "--results", R, "--grids-dir", f"{RES}/configs/grids",
           "--exclude", f"{R}/ncc/contaminated_test_ids.txt", "--out", f"{T}/week07_clean"], cwd=CODE)[-2500:])
print(run([sys.executable, "scripts/xai_tables.py", "--results", R, "--out", f"{T}/week07_xai_border"], cwd=CODE)[-800:])
'''

FIG_MAKE = r'''
# Figures 1 to 4, then a check against the copies already on GitHub, then push.
import pandas as pd, numpy as np
old = {f: pd.read_csv(f"{RES}/figures/figure_data/{f}") for f in
       ("fig1_privacy_utility.csv", "fig2_lira_roc.csv", "fig3_explanations.csv", "fig4_h5_noise.csv")
       if os.path.exists(f"{RES}/figures/figure_data/{f}")}
print(run([sys.executable, "scripts/make_figures.py", "--results", R, "--out", f"{RES}/figures"], cwd=CODE))
for f, o in old.items():
    n = pd.read_csv(f"{RES}/figures/figure_data/{f}")
    num = [c for c in o.columns if o[c].dtype.kind == "f" and c in n]
    diff = max(float(np.nanmax(np.abs(o[c].values - n[c].values))) for c in num) if len(o) == len(n) else float("inf")
    print(f"{f}: {len(n)} rows, largest difference from the committed version {diff:.2e}")
from IPython.display import Image, display
for f in ("fig1_privacy_utility", "fig2_lira_roc", "fig3_explanations", "fig4_h5_noise"):
    display(Image(f"{RES}/figures/{f}.png", width=900))
print("push tables", push_run(RES, "results/tables", f"Tables regenerated on Kaggle ({CODE_REF})"))
print("push figures", push_run(RES, "figures", f"Figures regenerated on Kaggle ({CODE_REF})"))
'''


FIG_XAI = r'''
# Grad-CAM examples (needs the curated images) and the explanation-accuracy statistics (D57).
from IPython.display import Image, display
hits = glob.glob("/kaggle/input/**/brain_mri_curated_v1.npz", recursive=True)
if not hits:
    raise SystemExit("Attach the dataset brain-mri-curated-v1 through Add Input, then rerun this cell.")
print(run([sys.executable, "scripts/make_xai_examples.py", "--data-dir", os.path.dirname(hits[0]),
           "--results", R, "--out", f"{RES}/figures"], cwd=CODE)[-4000:])
print(run([sys.executable, "scripts/xai_mediation.py", "--results", R, "--out", f"{T}/week07_xai_mediation"], cwd=CODE))
display(Image(f"{RES}/figures/fig6_gradcam_examples.png", width=900))
print("push tables", push_run(RES, "results/tables", f"Explanation statistics on Kaggle ({CODE_REF})"))
print("push figures", push_run(RES, "figures", f"Grad-CAM examples on Kaggle ({CODE_REF})"))
'''


REVIEW = r'''
# Reviewer analyses (D59), CPU only, a few minutes. No training and no images are read.
R = f"{RES}/results"
T = f"{R}/tables"
print(run([sys.executable, "scripts/mia_matched.py", "--results", R, "--grids-dir", f"{RES}/configs/grids",
           "--exclude", f"{R}/ncc/contaminated_test_ids.txt", "--out", f"{T}/week07_mia_matched"], cwd=CODE)[-6000:])
print(run([sys.executable, "scripts/class_sensitivity.py", "--results", R,
           "--out", f"{T}/week07_class_sensitivity"], cwd=CODE)[-4000:])
print(run([sys.executable, "scripts/xai_mediation.py", "--results", R, "--out", f"{T}/week07_xai_mediation"], cwd=CODE))
print("push tables", push_run(RES, "results/tables", f"Reviewer analyses on Kaggle ({CODE_REF})"))
'''


ACCOUNTING = r'''
# Step 7.1 (E2.2): per-patient epsilon of the frozen record-level runs, and the sigma of every Phase 7.4 arm. CPU only.
R = f"{RES}/results"
T = f"{R}/tables"
print(run([sys.executable, "scripts/patient_accounting.py", "--results", R, "--out", f"{T}/week13_patient_eps"],
          cwd=CODE)[-8000:])
os.makedirs(f"{RES}/configs", exist_ok=True)
print(run([sys.executable, "scripts/calibrate_v2.py", "--out", f"{RES}/configs/sigma_v2.csv"], cwd=CODE)[-3000:])
print("push tables", push_run(RES, "results/tables", f"Per-patient accounting on Kaggle ({CODE_REF})"))
print("push sigma", push_run(RES, "configs", f"Phase 7.4 sigma on Kaggle ({CODE_REF})"))
'''


SCREEN = r'''
# Step 7.2 (E1.1 to E1.5): screening L0 to L4, thresholds, recall on synthetic copies, contamination profile (D76).
from IPython.display import Image, display
import time
hits = glob.glob("/kaggle/input/**/brain_mri_curated_v1.npz", recursive=True)
if not hits:
    raise SystemExit("Attach the dataset brain-mri-curated-v1 through Add Input, then rerun this cell.")
DATA = os.path.dirname(hits[0])
t0 = time.time()
print(run([sys.executable, "scripts/screen_v2.py", "--data-dir", DATA, "--out", f"{RES}/results/screen"],
          cwd=CODE)[-12000:])
print(f"screening took {(time.time() - t0) / 60:.1f} min")
print("push screen", push_run(RES, "results/screen", f"Step 7.2 screening on Kaggle ({CODE_REF})"))
if os.path.exists(f"{RES}/results/screen/matches_L3_L4.png"):
    display(Image(f"{RES}/results/screen/matches_L3_L4.png", width=1000))
'''

RESCORE = r'''
# Re-score every stored v1 model on the screened-clean test subsets (stored predictions, no training).
print(run([sys.executable, "scripts/screen_rescore.py", "--results", f"{RES}/results", "--screen",
           f"{RES}/results/screen", "--out", f"{RES}/results/tables/week17_screened_clean"], cwd=CODE)[-8000:])
print("push tables", push_run(RES, "results/tables", f"Screened-clean re-scoring ({CODE_REF})"))
'''


UNITS = r'''
# Step 7.3 (D78, D79): recalibrated screening tables, pictures, graph units, per-patient epsilon, screened audits.
from IPython.display import Image, display
hits = glob.glob("/kaggle/input/**/brain_mri_curated_v1.npz", recursive=True)
if not hits:
    raise SystemExit("Attach the dataset brain-mri-curated-v1 through Add Input, then rerun this cell.")
DATA = os.path.dirname(hits[0])
R, T, SC = f"{RES}/results", f"{RES}/results/tables", f"{RES}/results/screen"
G = f"{RES}/configs/grids"
steps = [
    ["scripts/screen_recalibrate.py", "--screen", SC, "--out", f"{SC}/recal"],
    ["scripts/screen_rescore.py", "--results", R, "--screen", f"{SC}/recal", "--out", f"{T}/week17_screened_clean_recal"],
    ["scripts/screen_montage.py", "--data-dir", DATA, "--screen", f"{SC}/recal", "--pairs", f"{SC}/pairs.csv.gz",
     "--out", f"{SC}/recal"],
    ["scripts/units_v2.py", "--results", R, "--screen", f"{SC}/recal", "--pairs", f"{SC}/pairs.csv.gz",
     "--out", f"{R}/units"],
    ["scripts/mia_units.py", "--results", R, "--grids-dir", G, "--units", f"{R}/units/units.csv",
     "--out", f"{T}/week17_mia_units"],
    ["scripts/mia_matched.py", "--results", R, "--grids-dir", G, "--exclude", f"{SC}/recal/excluded_test.txt",
     "--out", f"{T}/week17_mia_screened"],
    ["scripts/mia_matched.py", "--results", R, "--grids-dir", G, "--exclude", f"{SC}/recal/excluded_test_stem.txt",
     "--out", f"{T}/week17_mia_screened_stem"],
]
for st in steps:
    print("=====", st[0])
    print(run([sys.executable] + st, cwd=CODE)[-6000:])
for sub in ("results/screen", "results/units", "results/tables"):
    print("push", sub, push_run(RES, sub, f"Step 7.3 on Kaggle ({CODE_REF})"))
for f in sorted(glob.glob(f"{SC}/recal/montage_*.png")):
    print(os.path.basename(f))
    display(Image(f, width=1000))
'''


NULL = r'''
# Step 7.2 per-image null (D80): best score of every Figshare image against Figshare images of other id stems,
# with the search exactly as applied (all pairs for L1 and L2, the shortlist for L3 and L4). About 1 to 1.5 hours.
hits = glob.glob("/kaggle/input/**/brain_mri_curated_v1.npz", recursive=True)
if not hits:
    raise SystemExit("Attach the dataset brain-mri-curated-v1 through Add Input, then rerun this cell.")
DATA = os.path.dirname(hits[0])
print(run([sys.executable, "scripts/screen_null.py", "--data-dir", DATA, "--screen", f"{RES}/results/screen",
           "--out", f"{RES}/results/screen/null.csv"], cwd=CODE)[-3000:])
print("push", push_run(RES, "results/screen/null.csv", f"Per-image null on Kaggle ({CODE_REF})"))
'''

# Step 7.3 rerun on the per-image calibration: same steps, outputs in recal_img, units_img and week17img_* tables.
UNITS_IMG = (UNITS.replace('f"{SC}/recal"', 'f"{SC}/recal_img"')
             .replace('"--out", f"{SC}/recal_img"]', '"--out", f"{SC}/recal_img", "--null", f"{SC}/null.csv"]', 1)
             .replace("/recal/", "/recal_img/").replace('f"{R}/units', 'f"{R}/units_img')
             .replace("week17_", "week17img_")
             .replace('("results/screen", "results/units", "results/tables")',
                      '("results/screen", "results/units_img", "results/tables")')
             .replace("# Step 7.3 (D78, D79):", "# Step 7.3 rerun with per-image thresholds (D80):"))


def build_units_null(name: str, ref: str, title: str) -> str:
    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": s.strip("\n")}
    intro = (f"# {name}, {title}\n\nSettings: **Accelerator None (CPU)**, **Internet On**, secret "
             "`kaggle_dpfl-braintumor` attached. Input: the dataset `brain-mri-curated-v1`.\n\n"
             f"Runs code commit `{ref}`: tests, then the per-image null of the screening scores (D80, about 1 to "
             "1.5 hours), then every Step 7.3 step again with thresholds that control the per-image false-match "
             "rate. Pushes `results/screen/null.csv`, `results/screen/recal_img/`, `results/units_img/` and "
             "`results/tables/week17img_*`. Uses no GPU quota.\n\n"
             "Generated by `scripts/make_launcher.py --kind units_null`, edit that script rather than this notebook.")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": intro},
             code(FIG_SETUP.format(ref=ref)), code(TESTS), code(NULL), code(UNITS_IMG)]
    return _write(name, cells)


def build_cpu(name: str, ref: str, title: str, post: list[str], push: list[str]) -> str:
    """A CPU notebook: tests, then the given commands, then a push of the given folders or files."""
    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": s.strip("\n")}
    intro = (f"# {name}, {title}\n\nSettings: **Accelerator None (CPU)**, **Internet On**, secret "
             "`kaggle_dpfl-braintumor` attached. No dataset needed.\n\n"
             f"Runs code commit `{ref}`: tests, then " + "; ".join(c.split()[0] for c in post) + ". Pushes "
             + ", ".join(f"`{p}`" for p in push) + ". Uses no GPU quota.\n\n"
             "Generated by `scripts/make_launcher.py --kind cpu`, edit that script rather than this notebook.")
    body = ("DATA = ''\n" + f"POST_CMDS = {json.dumps(post)}\n" + POST.strip("\n").replace(
        'print("push tables", push_run(RES, "results/tables", f"Post-run tables ({CODE_REF})"))',
        f"for sub in {json.dumps(push)}:\n    print('push', sub, push_run(RES, sub, f'{{title}} ({{CODE_REF}})'))"
        .replace("{title}", title.replace("'", ""))))
    cells = [{"cell_type": "markdown", "metadata": {}, "source": intro},
             code(FIG_SETUP.format(ref=ref)), code(TESTS), code(body)]
    return _write(name, cells)


def build_units(name: str, ref: str, title: str) -> str:
    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": s.strip("\n")}
    intro = (f"# {name}, {title}\n\nSettings: **Accelerator None (CPU)**, **Internet On**, secret "
             "`kaggle_dpfl-braintumor` attached. Input: the dataset `brain-mri-curated-v1` (for the pictures).\n\n"
             f"Runs code commit `{ref}`: tests, then the recalibrated screening tables (D78), the re-scored stored "
             "models, pictures of every new match, graph units with the per-patient epsilon, and the LiRA audits on "
             "screened non-members and on graph units (D79). Pushes `results/screen/recal/`, `results/units/` and "
             "`results/tables/week17_*`. Uses no GPU quota; about 10 to 20 minutes of CPU.\n\n"
             "Generated by `scripts/make_launcher.py --kind units`, edit that script rather than this notebook.")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": intro},
             code(FIG_SETUP.format(ref=ref)), code(TESTS), code(UNITS)]
    return _write(name, cells)


def build_screen(name: str, ref: str, title: str) -> str:
    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": s.strip("\n")}
    intro = (f"# {name}, {title}\n\nSettings: **Accelerator None (CPU)**, **Internet On** (ResNet-18 ImageNet "
             "weights are downloaded), secret `kaggle_dpfl-braintumor` attached. Input: the dataset "
             "`brain-mri-curated-v1`.\n\n"
             f"Runs code commit `{ref}`: tests, then `scripts/screen_v2.py` (thresholds from hard different-patient "
             "pairs, recall on 1000 synthetic copies per level, contamination of every image against other splits), "
             "then `scripts/screen_rescore.py` (balanced accuracy of every stored model on the screened-clean test "
             "sets). Pushes `results/screen/` and `results/tables/week17_screened_clean*`. Uses no GPU quota; about "
             "one to three hours of CPU.\n\n"
             "Generated by `scripts/make_launcher.py --kind screen`, edit that script rather than this notebook.")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": intro},
             code(FIG_SETUP.format(ref=ref)), code(TESTS), code(SCREEN), code(RESCORE)]
    return _write(name, cells)


def build_accounting(name: str, ref: str, title: str) -> str:
    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": s.strip("\n")}
    intro = (f"# {name}, {title}\n\nSettings: **Accelerator None (CPU)**, **Internet On**, secret "
             "`kaggle_dpfl-braintumor` attached. No input dataset is needed.\n\n"
             f"Runs code commit `{ref}`: tests, then the per-patient epsilon of every training unit under the frozen "
             "record-level runs (central, natural and Dirichlet partitions), then the noise multiplier of every "
             "Phase 7.4 slice-cap arm. Pushes `results/tables/week13_patient_eps*` and `configs/sigma_v2.csv`. "
             "Uses no GPU quota; about one to two hours of CPU.\n\n"
             "Generated by `scripts/make_launcher.py --kind accounting`, edit that script rather than this notebook.")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": intro},
             code(FIG_SETUP.format(ref=ref)), code(TESTS), code(ACCOUNTING)]
    return _write(name, cells)


def build_figures(name: str, ref: str, title: str) -> str:
    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": s.strip("\n")}
    intro = (f"# {name}, {title}\n\nSettings: **Accelerator None (CPU)**, **Internet On**, secret "
             "`kaggle_dpfl-braintumor` attached. Input: the dataset `brain-mri-curated-v1` (only the last cell, for the "
             "Grad-CAM examples, reads images). Everything else is computed from the run, audit and NCC files on GitHub.\n\n"
             f"Runs code tag `{ref}`: tests, then the tables behind the figures (clean test set, D51), then "
             "figures 1 to 4 with a comparison against the committed versions, then the Grad-CAM examples (Fig. 6) and "
             "the explanation-accuracy statistics, pushing tables and figures.\n\n"
             "Generated by `scripts/make_launcher.py --kind figures`, edit that script rather than this notebook.")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": intro},
             code(FIG_SETUP.format(ref=ref)), code(TESTS),
             code(FIG_TABLES), code(FIG_MAKE), code(FIG_XAI)]
    return _write(name, cells)


def build_ncc(name: str, ref: str, title: str) -> str:
    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": s.strip("\n")}
    intro = (f"# {name}, {title}\n\nSettings: **Accelerator None (CPU)**, **Internet On**, secret "
             "`kaggle_dpfl-braintumor` attached. Inputs: the dataset `brain-mri-curated-v1` (Part A), and for "
             "Part B the same raw inputs as notebook 02: the Figshare zips (output of 01-data-acquisition) and "
             "the Kaggle datasets sartajbhuvaji/brain-tumor-classification-mri and "
             "ahmedhamada0/brain-tumor-detection.\n\n"
             f"Runs code tag `{ref}`. Uses no GPU quota. Results go to `results/ncc/`.\n\n"
             "Generated by `scripts/make_launcher.py --kind ncc`, edit that script rather than this notebook.")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": intro},
             code(NCC_SETUP.format(ref=ref)), code(NCC_A), code(NCC_B)]
    return _write(name, cells)


def _write(name: str, cells: list) -> str:
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                      "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 4}
    path = os.path.join(ROOT, "notebooks", "kaggle", f"{name}.ipynb")
    json.dump(nb, open(path, "w"), indent=1)
    return path


SELECT = r'''
# Learning-rate selection by the rule fixed in advance (lowest best validation loss, scripts/select_lr.py, D30, D73,
# D75). Writes the follow-up grids (seeds 1 to 5 at the selected lr) and the selection tables, then pushes them.
for g in SELECT_GRIDS:
    print(run([sys.executable, "scripts/select_lr.py", "--grid", f"configs/grids/{g}.yaml",
               "--runs", f"{RES}/results/runs", "--seeds", "1", "2", "3", "4", "5",
               "--out", f"{RES}/configs/grids/{g}_seeds.yaml",
               "--table", f"{RES}/results/tables/{g}_selection.csv"], cwd=CODE)[-3000:])
print("push grids", push_run(RES, "configs/grids", f"Follow-up grids from lr selection ({CODE_REF})"))
print("push tables", push_run(RES, "results/tables", f"Learning-rate selection tables ({CODE_REF})"))
'''


POST = r'''
# CPU scripts after the runs (tables only, pushed to results/tables). Each entry is the script and its arguments;
# {RES}, {CODE} and {DATA} are filled in here.
for cmd in POST_CMDS:
    args = [a.format(RES=RES, CODE=CODE, DATA=DATA) for a in cmd.split()]
    print("=====", args[0])
    print(run([sys.executable] + args, cwd=CODE)[-6000:])
print("push tables", push_run(RES, "results/tables", f"Post-run tables ({CODE_REF})"))
'''


def build_select(name: str, ref: str, grids: list[str], select: list[str], title: str,
                 post: list[str] | None = None) -> str:
    nb = build(name, ref, grids, title)
    d = json.load(open(nb))
    if select:
        d["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": (f"SELECT_GRIDS = {json.dumps(select)}\n" + SELECT.strip("\n"))})
        d["cells"][0]["source"] += ("\n\nA later cell applies the learning-rate rule to " + ", ".join(select)
                                    + " and pushes the follow-up grids `<grid>_seeds.yaml`.")
    if post:
        d["cells"].append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": (f"POST_CMDS = {json.dumps(post)}\n" + POST.strip("\n"))})
        d["cells"][0]["source"] += ("\n\nThe last cell runs on CPU after the runs: " + "; ".join(
            c.split()[0] for c in post) + ".")
    json.dump(d, open(nb, "w"), indent=1)
    return nb


def build(name: str, ref: str, grids: list[str], title: str) -> str:
    def code(s):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                "source": s.strip("\n")}
    intro = (f"# {name}, {title}\n\nSettings: **Accelerator GPU T4 x2**, **Internet On**, secret "
             "`kaggle_dpfl-braintumor` attached, input `brain-mri-curated-v1` added.\n\n"
             f"Runs code tag `{ref}` on grids {', '.join(grids)}. Code and results working copies live "
             "in `/tmp`, so neither is saved in the notebook output, and the token exists only in an "
             "environment variable. Checkpoints are copied to `/kaggle/working/checkpoints`.\n\n"
             "Generated by `scripts/make_launcher.py`, edit that script rather than this notebook.")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": intro},
             code(SETUP.format(ref=ref, grids=json.dumps(grids))), code(TESTS), code(SMOKE),
             code(GRID), code(SUMMARY)]
    return _write(name, cells)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--grids", nargs="+", required=True)
    ap.add_argument("--title", default="grid run")
    ap.add_argument("--select", nargs="*", default=[], help="grids to run lr selection on (kind grid_select)")
    ap.add_argument("--post", nargs="*", default=[], help="CPU commands after the runs (kind grid_select, cpu)")
    ap.add_argument("--push", nargs="*", default=["results/tables"], help="paths to push (kind cpu)")
    ap.add_argument("--kind", choices=["grid_select", "grid", "audit", "lira", "recover", "ncc", "figures", "review", "accounting", "screen", "units", "units_null", "cpu"], default="grid")
    ap.add_argument("--xai-grids", nargs="*", default=[])
    ap.add_argument("--needs", default="the earlier launchers", help="launcher outputs to attach (audit)")
    a = ap.parse_args()
    for g in a.grids + a.xai_grids:
        assert os.path.exists(os.path.join(ROOT, "configs", "grids", f"{g}.yaml")), g
    if a.kind == "grid_select":
        print(build_select(a.name, a.ref, a.grids, a.select, a.title, a.post))
    elif a.kind == "cpu":
        print(build_cpu(a.name, a.ref, a.title, a.post, a.push))
    elif a.kind == "units_null":
        print(build_units_null(a.name, a.ref, a.title))
    elif a.kind == "units":
        print(build_units(a.name, a.ref, a.title))
    elif a.kind == "screen":
        print(build_screen(a.name, a.ref, a.title))
    elif a.kind == "accounting":
        print(build_accounting(a.name, a.ref, a.title))
    elif a.kind == "review":
        print(build_review(a.name, a.ref, a.title))
    elif a.kind == "figures":
        print(build_figures(a.name, a.ref, a.title))
    elif a.kind == "ncc":
        print(build_ncc(a.name, a.ref, a.title))
    elif a.kind == "recover":
        print(build_recover(a.name, a.ref, a.title))
    elif a.kind == "lira":
        print(build_lira(a.name, a.ref, a.title))
    elif a.kind == "audit":
        print(build_audit(a.name, a.ref, a.grids, a.xai_grids, a.needs, a.title))
    else:
        print(build(a.name, a.ref, a.grids, a.title))
