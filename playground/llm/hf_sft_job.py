"""Fine-tune the planner (train_sft.py) as a Hugging Face Job and bring back a Q4_0 GGUF for llama.cpp.

    python playground/llm/hf_sft_job.py --namespace MicroSoCCat --name planner-2b-lr1e5 --data train.jsonl \\
        --model Qwen/Qwen3.5-2B --lr 1e-5 [--max-steps 5] [--flavor a100-large] [--dry-run]

The job installs transformers, trains, converts the result to GGUF with llama.cpp (f16, then Q4_0, the format the
playground runs) and uploads the Q4_0 file, the training log and the base model's name to the private model repo
<namespace>/soccat-<name>. The planner code and the data go to the private dataset repo <namespace>/soccat-planner-src.
The HF token is a job secret, never in the command.
"""
from __future__ import annotations

import argparse
import datetime as dt
import shlex
import sys
import tarfile
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, Volume, get_token

HERE = Path(__file__).resolve().parent
IMAGE = "pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime"
BOOTSTRAP = r"""
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive PIP_ROOT_USER_ACTION=ignore PYTHONUNBUFFERED=1 PIP_BREAK_SYSTEM_PACKAGES=1
PY=$(command -v python || command -v python3)
echo "[job] python $PY"
apt-get update -qq
apt-get install -qq -y --no-install-recommends git cmake build-essential ca-certificates >/dev/null
$PY -m pip install -q "transformers>=5" accelerate sentencepiece flash-linear-attention   # fast path for Qwen3.5's linear attention
mkdir -p /work/out && cd /work && tar -xzf "/src/$SRC_TARBALL"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
$PY -c "import torch, transformers; print('[job] torch', torch.__version__, 'transformers', transformers.__version__)"
( git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /work/llama.cpp && cd /work/llama.cpp \
  && cmake -B build -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF >/dev/null \
  && cmake --build build --target llama-quantize -j 8 >/dev/null && echo "[job] llama-quantize built" ) > /work/out/llama-build.log 2>&1 &
BUILD=$!
echo "[job] train_sft.py $SFT_ARGS"
eval $PY train_sft.py $SFT_ARGS --out /work/hf 2>&1 | tee /work/out/train.log
wait $BUILD || { cat /work/out/llama-build.log; exit 1; }
$PY -m pip install -q /work/llama.cpp/gguf-py
$PY - <<'PY'
import os, shutil
from huggingface_hub import snapshot_download
src = snapshot_download(os.environ["BASE_MODEL"], allow_patterns=["*.json", "*.jinja", "*.txt"])
for f in os.listdir(src):      # tokenizer / chat template files the save may have left out
    if not os.path.exists(os.path.join("/work/hf", f)) and not f.startswith("model.safetensors"):
        shutil.copy(os.path.join(src, f), "/work/hf")
PY
$PY /work/llama.cpp/convert_hf_to_gguf.py /work/hf --outtype f16 --outfile /work/model-f16.gguf 2>&1 | tail -3
/work/llama.cpp/build/bin/llama-quantize /work/model-f16.gguf "/work/out/$GGUF_NAME" Q4_0 2>&1 | tail -2
echo "$BASE_MODEL $SFT_ARGS" > /work/out/trained-from.txt
$PY -c "
import os
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path='/work/out', repo_id=os.environ['OUT_REPO'], repo_type='model')
print('[job] uploaded to', os.environ['OUT_REPO'])"
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--namespace", required=True)
    ap.add_argument("--name", required=True, help="run name; output repo <namespace>/soccat-<name>")
    ap.add_argument("--data", required=True, type=Path, help="gen_data.py output")
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--flavor", default="a100-large")
    ap.add_argument("--timeout", default="1h")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    sft = ["--model", a.model, "--data", "train.jsonl", "--lr", str(a.lr), "--epochs", str(a.epochs), "--bs", str(a.bs)]
    sft += ["--max-steps", str(a.max_steps)] if a.max_steps else []
    src_repo, out_repo = f"{a.namespace}/soccat-planner-src", f"{a.namespace}/soccat-{a.name}"
    env = {"SRC_TARBALL": f"planner-{a.name}-{stamp}.tar.gz", "SFT_ARGS": " ".join(shlex.quote(x) for x in sft),
           "BASE_MODEL": a.model, "OUT_REPO": out_repo, "GGUF_NAME": f"{a.name}-Q4_0.gguf"}
    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / env["SRC_TARBALL"]
        with tarfile.open(tar_path, "w:gz") as tar:
            for f in sorted(HERE.glob("*.py")):
                tar.add(f, arcname=f.name)
            tar.add(a.data, arcname="train.jsonl")
        print(f"[src] {tar_path.stat().st_size / 1e6:.2f} MB; job {a.namespace} {a.flavor} timeout {a.timeout}")
        print(f"[job] train_sft.py {env['SFT_ARGS']} -> {out_repo}")
        if a.dry_run:
            return 0
        token = get_token()
        if not token:
            raise SystemExit("no HF token: run `hf auth login`")
        api = HfApi()
        api.create_repo(src_repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=str(tar_path), path_in_repo=tar_path.name, repo_id=src_repo, repo_type="dataset")
        api.create_repo(out_repo, repo_type="model", private=True, exist_ok=True)
    job = api.run_job(image=IMAGE, command=["bash", "-c", BOOTSTRAP], env=env, secrets={"HF_TOKEN": token},
                      flavor=a.flavor, timeout=a.timeout, namespace=a.namespace,
                      volumes=[Volume(type="dataset", source=src_repo, mount_path="/src", read_only=True)])
    print(f"[job] {job.id} {job.url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
