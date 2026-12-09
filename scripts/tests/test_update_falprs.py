import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import tensorrt_plans as plans


def executable(path, body):
    path.write_text("#!/bin/bash\nset -eu\n" + body)
    path.chmod(0o755)


@pytest.mark.parametrize("phase", ["--install", "all"])
def test_updated_onnx_with_existing_engine(tmp_path, monkeypatch, phase):
    scripts = tmp_path / "scripts"
    cache = tmp_path / "temp"
    work = tmp_path / "installation"
    bin_dir = tmp_path / "bin"
    for path in (scripts, cache, work, bin_dir):
        path.mkdir()
    monkeypatch.setenv("FALPRS_WORKDIR", str(work))
    monkeypatch.delenv("ARCFACE_SHA1", raising=False)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    updater = shutil.copy(SCRIPTS / "update_falprs.sh", scripts)
    (tmp_path / "Cargo.toml").write_text('[workspace.package]\nversion = "1.3.0"\n')
    executable(work / "falprs", "echo 1.3.0")
    for script in ("prepare_config.sh", "sql_frs.sh", "sql_lprs.sh"):
        executable(scripts / script, "exit 0")

    checksum = hashlib.sha1(b"new").hexdigest()
    (scripts / "tensorrt_plans.py").write_text(f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(SCRIPTS)!r})
import tensorrt_plans as plans
plans.ONNX_DIR = Path({str(cache)!r})
for model in plans.REGULAR_MODELS:
    model['sha1'] = {checksum!r}
plans.main()
""")
    executable(bin_dir / "sudo", '''
case "$1" in
    TRITON_VERSION=*) exec env "$@" ;;
    docker|systemctl) exec "$@" ;;
    sed) exit 0 ;;
    *) exit 99 ;;
esac''')
    executable(bin_dir / "nvidia-smi", 'echo "Test GPU, 8.6"')
    executable(bin_dir / "wget", 'printf new > "$4"')
    executable(bin_dir / "systemctl", '[[ "$1" != is-active ]]')
    executable(bin_dir / "docker", '''
if [[ "$1" == run ]]; then
    commands=${!#}
    compiler=/usr/src/tensorrt/bin/trtexec
    bash "${@: -2:1}" "${commands//"$compiler"/trtexec}"
fi''')
    executable(bin_dir / "trtexec", '''
engine=${!#}
engine=${engine#--saveEngine=/destination/}
out="$FALPRS_WORKDIR/model_repository/$engine"
echo partial > "$out"
if [[ "$engine" == lprnet_yolo/* && -f "$FALPRS_WORKDIR/fail" ]]; then exit 1; fi
echo ready > "$out"''')

    engines = {}
    for model in [plans.get_arcface_info(None), *plans.REGULAR_MODELS]:
        (cache / model["onnx"]).write_bytes(b"old" if model["key"] == "lprnet_yolo" else b"new")
        engine = work / "model_repository" / model["key"] / "1" / model["output_pattern"].format(suffix="")
        engine.parent.mkdir(parents=True)
        engine.write_text("old")
        engines[model["key"]] = engine

    if phase == "--install":
        for _ in range(2):
            build = subprocess.run([updater, "--build"], capture_output=True, text=True, check=True)
            assert "MODELS_LIST: lprnet_yolo\n" in build.stdout
        assert engines["lprnet_yolo"].read_text() == "old"

    # A missing engine discovered after build must join the cached ONNX update.
    engines["scrfd"].unlink()
    args = [updater, phase] if phase == "--install" else [updater]
    fail = work / "fail"
    fail.touch()
    assert subprocess.run(args).returncode != 0
    assert engines["lprnet_yolo"].read_text().strip() == "partial"
    assert not engines["scrfd"].exists()
    fail.unlink()
    subprocess.run(args, check=True)
    for key in ("lprnet_yolo", "scrfd"):
        assert engines[key].read_text().strip() == "ready"
    assert engines["arcface"].read_text() == "old"
    build = subprocess.run([updater, "--build"], capture_output=True, text=True, check=True)
    assert "All TensorRT plans are up to date." in build.stdout
