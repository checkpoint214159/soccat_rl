"""Run scripts/soccat_combine_skills.py as a Hugging Face Job (SoCCat's combined training; `uv run train --hf-jobs`
only runs registered tasks).

    python scripts/hf/combine_job.py --namespace MicroSoCCat --flavor a100-large --name five-volt-smoke \\
        --file init/rl3_68.pt=/path/to/rl3_68.pt -- \\
        --init init/rl3_68.pt --ppo ... --out out

Everything after `--` goes to soccat_combine_skills.py, run from the repo root in the job. `--file DEST=SRC` puts a local
file (checkpoints the run starts from) at DEST in that folder. The tracked files of this checkout, committed or not, and
the --file files go to the private dataset repo <namespace>/soccat-training-src, mounted read-only in the job.
`--keep-output` uploads --out's folder to the private model repo <namespace>/soccat-<name> at the end; without it nothing
leaves the job but its log (enough for speed tests). The HF token is passed as a job secret, never in the command.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, Volume, get_token

IMAGE = "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime"      # as src/mjlab_microduck/hf_jobs.py
BOOTSTRAP = r"""
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -qq -y --no-install-recommends git curl ca-certificates xz-utils >/dev/null
curl -LsSf https://astral.sh/uv/0.11.30/install.sh | sh >/dev/null
export PATH="/root/.local/bin:$PATH" UV_LINK_MODE=copy WANDB_MODE=disabled   # no MUJOCO_GL: nothing renders, and the image has no EGL
mkdir -p /work && cd /work && tar -xzf "/src/$SRC_TARBALL"
echo "[job] source $GIT_SHA; uv sync"
uv sync --no-progress
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "[job] soccat_combine_skills.py $COMBINE_ARGS"
set +e
eval uv run --no-sync python scripts/soccat_combine_skills.py $COMBINE_ARGS
RC=$?
set -e
echo "[job] training exited with $RC"
if [ "${KEEP_OUTPUT:-0}" = 1 ] && [ -d "$OUT_DIR" ]; then
    uv run --no-sync python -c "
import os
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path=os.environ['OUT_DIR'], repo_id=os.environ['OUT_REPO'], repo_type='model')
print('[job] uploaded', os.environ['OUT_DIR'], 'to', os.environ['OUT_REPO'])"
fi
exit $RC
"""


def main() -> int:
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("put the training arguments after --")
    k = argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--namespace", required=True, help="HF account or organisation that pays and owns the repos")
    ap.add_argument("--flavor", required=True, help="e.g. a100-large, h200 (hf jobs hardware)")
    ap.add_argument("--name", required=True, help="short run name, e.g. five-volt-s1")
    ap.add_argument("--timeout", default="1h", help="the job is stopped (and billing ends) after this, e.g. 30m, 6h")
    ap.add_argument("--file", action="append", default=[], metavar="DEST=SRC", help="local file to put in the job")
    ap.add_argument("--keep-output", action="store_true", help="upload --out's folder to <namespace>/soccat-<name>")
    ap.add_argument("--dry-run", action="store_true", help="build everything, upload and submit nothing")
    a, train = ap.parse_args(argv[:k]), argv[k + 1:]
    out = train[train.index("--out") + 1] if "--out" in train else None
    if a.keep_output and not out:
        raise SystemExit("--keep-output needs --out in the training arguments")

    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"]).decode().strip())
    sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root).decode().strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root).strip())
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    src_repo, out_repo = f"{a.namespace}/soccat-training-src", f"{a.namespace}/soccat-{a.name}"
    extra = []
    for f in a.file:
        dest, _, src = f.partition("=")
        if not src or not Path(src).is_file() or Path(dest).is_absolute() or ".." in Path(dest).parts:
            raise SystemExit(f"--file {f!r}: want DEST=SRC with SRC an existing file and DEST a relative path")
        extra.append((dest, Path(src)))
    env = {"SRC_TARBALL": f"src-{a.name}-{stamp}.tar.gz", "GIT_SHA": sha + ("+uncommitted" if dirty else ""),
           "COMBINE_ARGS": " ".join(shlex.quote(x) for x in train), "KEEP_OUTPUT": "1" if a.keep_output else "0",
           "OUT_DIR": out or "", "OUT_REPO": out_repo}
    for k in ("MICRODUCK_PLASTIC_GEARS", "MICRODUCK_WARM_START"):     # read at import: must reach the job (AGENTS.md)
        if os.environ.get(k):
            env[k] = os.environ[k]
    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / env["SRC_TARBALL"]
        files = subprocess.check_output(["git", "ls-files", "-c"], cwd=root).decode().splitlines()
        with tarfile.open(tar_path, "w:gz") as tar:
            for rel in files:
                if (root / rel).is_file():
                    tar.add(root / rel, arcname=rel)
            for dest, src in extra:
                tar.add(src, arcname=dest)
        print(f"[src] {sha}{' (+ uncommitted changes)' if dirty else ''}, {tar_path.stat().st_size / 1e6:.1f} MB, "
              f"extra files: {[d for d, _ in extra]}")
        print(f"[job] {a.namespace} {a.flavor} timeout {a.timeout}: soccat_combine_skills.py {env['COMBINE_ARGS']}")
        print(f"[job] output: {'-> ' + out_repo if a.keep_output else 'log only'}")
        if a.dry_run:
            return 0
        token = get_token()
        if not token:
            raise SystemExit("no HF token: run `hf auth login`")
        api = HfApi()
        api.create_repo(src_repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=str(tar_path), path_in_repo=tar_path.name, repo_id=src_repo, repo_type="dataset")
        if a.keep_output:
            api.create_repo(out_repo, repo_type="model", private=True, exist_ok=True)
    job = api.run_job(image=IMAGE, command=["bash", "-c", BOOTSTRAP], env=env, secrets={"HF_TOKEN": token},
                      flavor=a.flavor, timeout=a.timeout, namespace=a.namespace,
                      volumes=[Volume(type="dataset", source=src_repo, mount_path="/src", read_only=True)])
    print(f"[job] {job.id} {job.url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
