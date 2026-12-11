import fcntl
import os
import sys
import subprocess
import hashlib
import shutil
from pathlib import Path

ONNX_DIR = Path(__file__).resolve().parents[1] / 'temp'

REGULAR_MODELS = [
    {
        'key': 'barcode_detection',
        'onnx': 'barcode_detection.onnx',
        'sha1': 'a114dc0a69aface32041d69f86c1ced13169f974',
        'id': '19Lf1lXFUgLGtsZLjLkcTfyQC38KyI20n',
        'template': 'barcode_detection_{suffix}.engine',
        'shape_args': '--minShapes=images:1x3x320x320 --optShapes=images:8x3x320x320 --maxShapes=images:8x3x320x320',
        'output_pattern': 'barcode_detection{suffix}.engine',
    },
    {
        'key': 'genet',
        'onnx': 'genet_small_custom_ft.onnx',
        'sha1': '4c31a127efd1c7b13a925fbae93785019be3e473',
        'id': '1tIBqGBPb5Pgss0b2wIOqNv9BpcSar76-',
        'template': 'model_{suffix}.plan',
        'shape_args': '',
        'output_pattern': 'model{suffix}.plan',
    },
    {
        'key': 'lpcnet_vit',
        'onnx': 'lpcnet_fastvit.onnx',
        'sha1': '68b6487cb417bea0945bc45ab1bb12a43b4a6300',
        'id': '1W7tx4Isc-5wbWXjzi9kAd89Bn9CQlYs0',
        'template': 'lpcnet_fastvit_{suffix}.engine',
        'shape_args': '--minShapes=input:1x3x256x256 --optShapes=input:8x3x256x256 --maxShapes=input:8x3x256x256',
        'output_pattern': 'lpcnet_fastvit{suffix}.engine',
    },
    {
        'key': 'lpdnet_yolo',
        'onnx': 'lpdnet_yolo_v2.onnx',
        'sha1': 'e81fd42d26d0e1e9c9e66c6e259c61c29fc50d05',
        'id': '1o--KonChXshsxMSVaEn6VX9pE0I4TxRA',
        'template': 'lpdnet_yolo_{suffix}.engine',
        'shape_args': '--minShapes=images:1x3x640x640 --optShapes=images:8x3x640x640 --maxShapes=images:8x3x640x640',
        'output_pattern': 'lpdnet_yolo{suffix}.engine',
    },
    {
        'key': 'lprnet_yolo',
        'onnx': 'lprnet_yolo_v2.onnx',
        'sha1': '48dd252c37194abdf47c0b458160e02218e1eeed',
        'id': '1n-N8cc4S0AqFClPdfIt2wHSluTDZuxcR',
        'template': 'lprnet_yolo_{suffix}.engine',
        'shape_args': '--minShapes=images:1x3x320x320 --optShapes=images:8x3x320x320 --maxShapes=images:8x3x320x320',
        'output_pattern': 'lprnet_yolo{suffix}.engine',
    },
    {
        'key': 'scrfd',
        'onnx': 'scrfd_10g_bnkps.onnx',
        'sha1': 'e94f6c810fcf5b17602b10c6dc24bd39fd568a52',
        'id': '1ug1uimJzuwDqbxQPYCWEDAYumDXaj1f2',
        'template': 'model_{suffix}.plan',
        'shape_args': '--shapes=input.1:1x3x320x320',
        'output_pattern': 'model{suffix}.plan',
    },
    {
        'key': 'vcnet_vit',
        'onnx': 'vcnet_fastvit.onnx',
        'sha1': 'fdc2d22b4f378bdf249df121c829bd5d81c8cefb',
        'id': '1OmjxzN48lyw-r4Ixt6vvVlmybS7aY8nZ',
        'template': 'vcnet_fastvit_{suffix}.engine',
        'shape_args': '--minShapes=input:1x3x256x256 --optShapes=input:8x3x256x256 --maxShapes=input:8x3x256x256',
        'output_pattern': 'vcnet_fastvit{suffix}.engine',
    },
    {
        'key': 'vdnet_yolo',
        'onnx': 'vdnet_yolo.onnx',
        'sha1': 'a5a7a8701818c565bebbc9b2288da2b8130a864e',
        'id': '1BPwVSvI1qytIO2WlCzdz6lGXVo_IiQ2E',
        'template': 'vdnet_yolo_{suffix}.engine',
        'shape_args': '--minShapes=images:1x3x640x640 --optShapes=images:8x3x640x640 --maxShapes=images:8x3x640x640',
        'output_pattern': 'vdnet_yolo{suffix}.engine',
    },
    {
        'key': 'uodnet',
        'onnx': 'urbanomnidetect_v2_l_640_o2m.onnx',
        'sha1': '780006f739019d7f4f58c887f71f208712d7bf54',
        'id': '1JRI70bna7ubzSWRBPhT9CWSktY0GWLb3',
        'template': 'uodnet_{suffix}.engine',
        'shape_args': '--minShapes=images:1x3x32x32 --optShapes=images:8x3x640x640 --maxShapes=images:8x3x1024x1024',
        'output_pattern': 'uodnet{suffix}.engine',
    },
]

MODEL_TEMPLATES = {
    'arcface': "model_{suffix}.plan",
    'barcode_detection': "barcode_detection_{suffix}.engine",
    'genet': "model_{suffix}.plan",
    'lpdnet_yolo': "lpdnet_yolo_{suffix}.engine",
    'lpcnet_vit': "lpcnet_fastvit_{suffix}.engine",
    'lprnet_yolo': "lprnet_yolo_{suffix}.engine",
    'scrfd': "model_{suffix}.plan",
    'vcnet_vit': "vcnet_fastvit_{suffix}.engine",
    'vdnet_yolo': "vdnet_yolo_{suffix}.engine",
    'uodnet': "uodnet_{suffix}.engine",
}

# Models that the service no longer uses: their directories are removed from the model repository,
# since Triton loads every model it finds there. Directories of unknown models are left as they are.
OBSOLETE_MODELS = [
    'ovdnet',
]


def get_arcface_info(arcface_sha1):
    if arcface_sha1 == '4fd7dce20b6987ba89910eda8614a33eb3593216':
        return {
            'key': 'arcface',
            'onnx': 'glint_r50.onnx',
            'id': '102F98ufVggXyXbWKXCF6tWdIk21FIvhS',
            'template': 'model_{suffix}.plan',
            'shape_args': '--shapes=input.1:1x3x112x112',
            'output_pattern': 'model{suffix}.plan',
        }
    else:
        return {
            'key': 'arcface',
            'onnx': 'glint360k_r50.onnx',
            'id': '1aO2QfGAd8cVsZ-V-X5Wb8YJsm0BdscRT',
            'template': 'model_{suffix}.plan',
            'shape_args': '--shapes=input.1:1x3x112x112',
            'output_pattern': 'model{suffix}.plan',
        }


def get_gpu_info():
    cc_set = set()
    gpus = []
    try:
        r = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,compute_cap', '--format=csv,noheader'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True
        )
        gpus = list(filter(None, r.stdout.decode('utf-8').split("\n")))
    except Exception:
        print("Error executing nvidia-smi.")
        sys.exit(1)

    if len(gpus) == 0:
        print("No GPUs found.")
        return {}

    gpu_info = {}
    for i, gpu in enumerate(gpus):
        device_name = gpu.split(',')[0].strip()
        device_name_parts = device_name.split(' ')
        if len(device_name_parts) > 2:
            device_name_parts = device_name_parts[-2:]
        device_name = ''.join(device_name_parts).lower()
        cc = gpu.split(',')[1].strip()
        if cc not in cc_set:
            gpu_info[i] = [device_name, cc]
            cc_set.add(cc)

    return gpu_info


def calc_sha1(filepath):
    h = hashlib.sha1()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def ensure_wget():
    if not shutil.which('wget'):
        try:
            subprocess.run(['apt-get', 'install', '-y', 'wget'], check=True)
        except Exception:
            print("Error installing wget.")
            sys.exit(1)


def ensure_model_onnx(model):
    dest_path = ONNX_DIR / model['onnx']
    updated = dest_path.with_suffix('.onnx.updated')
    expected_sha1 = model.get('sha1')

    if dest_path.is_file() and (not expected_sha1 or calc_sha1(dest_path) == expected_sha1):
        return updated.exists()

    ensure_wget()
    download_url = f"https://drive.usercontent.google.com/download?id={model['id']}&confirm=y"
    download = dest_path.with_suffix('.onnx.part')
    try:
        subprocess.run(
            ['wget', '--content-disposition', download_url, '-O', download],
            check=True
        )
        if expected_sha1 and calc_sha1(download) != expected_sha1:
            sys.exit(f"Checksum mismatch for {model['onnx']}.")
        # Existing installations without a revision can trust only the original cached ONNX.
        updated.touch()
        download.replace(dest_path)
    except Exception:
        print(f"Error downloading {model['key']} model.")
        sys.exit(1)
    finally:
        download.unlink(missing_ok=True)

    return True


def obsolete_model_dirs(falprs_workdir):
    rep_dir = os.path.join(falprs_workdir, 'model_repository')
    return [os.path.join(rep_dir, key) for key in OBSOLETE_MODELS
            if os.path.lexists(os.path.join(rep_dir, key))]


def remove_obsolete_models(falprs_workdir):
    for path in obsolete_model_dirs(falprs_workdir):
        print(f"Removing obsolete model {os.path.basename(path)}")
        try:
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
        except Exception:
            print(f"Error removing {path}")
            sys.exit(1)


def prepare_and_check(falprs_workdir, models, forced_models=()):
    gpu_info = get_gpu_info()
    commands = []
    revisions_to_install = {}
    if not gpu_info:
        return commands, revisions_to_install, gpu_info

    for model in models:
        cache_updated = ensure_model_onnx(model)
        revision = model.get('sha1', model['id'])
        for i, gpu in gpu_info.items():
            suffix = "" if len(gpu_info) == 1 else f"_{gpu[0]}"
            plan_filename = model['output_pattern'].format(suffix=suffix)
            plan_path = os.path.join(falprs_workdir, 'model_repository', model['key'], '1', plan_filename)
            plan_exists = os.path.isfile(plan_path)
            revision_file = Path(falprs_workdir, '.tensorrt-plans', model['key'], plan_filename)
            onnx_updated = revision_file.read_text() != revision if revision_file.is_file() else cache_updated

            if model['key'] in forced_models or onnx_updated or not plan_exists:
                revisions_to_install[revision_file] = revision
                shape_part = f" {model['shape_args']}" if model['shape_args'] else ""
                cmd = f"CUDA_DEVICE_ORDER=PCI_BUS_ID /usr/src/tensorrt/bin/trtexec --device={i} --onnx=/source/{model['onnx']}{shape_part} --saveEngine=/destination/{model['key']}/1/{plan_filename}"
                commands.append(cmd)

    return commands, revisions_to_install, gpu_info


def update_configs(falprs_workdir, gpu_info):
    cc_model_filenames = {}
    if len(gpu_info) > 1:
        for i, gpu in gpu_info.items():
            device_name = gpu[0]
            cc = gpu[1]
            for key, tmpl in MODEL_TEMPLATES.items():
                if key not in cc_model_filenames:
                    cc_model_filenames[key] = []
                cc_model_filenames[key].append({
                    'key': cc,
                    'value': tmpl.format(suffix=device_name),
                })

    template_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'model_repository_templates'))
    rep_dir = os.path.join(falprs_workdir, 'model_repository')
    Path(rep_dir).mkdir(parents=True, exist_ok=True)

    for key in MODEL_TEMPLATES:
        cc_models = []
        if key in cc_model_filenames:
            for m in cc_model_filenames[key]:
                cc_models.append(f"  {{\n    key: \"{m['key']}\"\n    value: \"{m['value']}\"\n  }}")
        cc_option = ""
        if len(cc_models) > 0:
            cc_option = "cc_model_filenames [\n" + ',\n'.join(cc_models) + "\n]"

        src_config_file = os.path.join(template_dir, key, 'config.pbtxt')
        try:
            with open(src_config_file, 'r') as f:
                data = f.read()
        except Exception:
            print(f"Error opening file {src_config_file}")
            sys.exit(1)

        dst_model_dir = os.path.join(rep_dir, key)
        dst_ver_dir = os.path.join(dst_model_dir, '1')
        Path(dst_ver_dir).mkdir(parents=True, exist_ok=True)

        dst_config_file = os.path.join(dst_model_dir, 'config.pbtxt')
        data = data.replace('%cc_model_filenames%', cc_option)
        try:
            with open(dst_config_file, 'w') as f:
                f.write(data)
        except Exception:
            print(f"Error saving file {dst_config_file}")
            sys.exit(1)


def plan(falprs_workdir, models_to_regenerate):
    obsolete = obsolete_model_dirs(falprs_workdir)
    if not models_to_regenerate and not obsolete:
        print("All TensorRT plans are up to date.")
        print("Triton Inference Server does not need to be restarted.")
        sys.exit(0)
    else:
        model_list = sorted(models_to_regenerate)
        if model_list:
            print("TensorRT plans need to be regenerated for:")
            for key in model_list:
                print(f"  {key}")
        if obsolete:
            print("Obsolete models need to be removed from the model repository:")
            for path in obsolete:
                print(f"  {os.path.basename(path)}")
        model_str = ' '.join(model_list)
        print(f"MODELS_LIST: {model_str}")
        sys.exit(10)


def generate(falprs_workdir, commands, revisions_to_install, gpu_info):
    triton_version = os.environ.get('TRITON_VERSION', '24.09')
    remove_obsolete_models(falprs_workdir)
    if not commands:
        print("All TensorRT plans are up to date.")
        return

    update_configs(falprs_workdir, gpu_info)
    for revision_file in revisions_to_install:
        revision_file.parent.mkdir(parents=True, exist_ok=True)
        revision_file.write_text('pending')

    try:
        subprocess.run([
            'docker', 'run', '--gpus', 'all', '--rm',
            '-v', f"{ONNX_DIR}:/source",
            '-v', f"{falprs_workdir}/model_repository:/destination",
            '--entrypoint=bash',
            f"nvcr.io/nvidia/tritonserver:{triton_version}-py3",
            '-ec', "\n".join(commands)
        ], check=True)
    except subprocess.CalledProcessError:
        sys.exit("Error creating TensorRT plans.")

    for revision_file, revision in revisions_to_install.items():
        revision_file.write_text(revision)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if mode not in ('plan', 'generate', 'all'):
        sys.exit(f"Unknown mode: {mode}. Use 'plan', 'generate', or 'all'.")
    falprs_workdir = os.environ.get('FALPRS_WORKDIR', '/opt/falprs')
    arcface_sha1 = os.environ.get('ARCFACE_SHA1', '3642b396053aa5e9cd4518de66baf0d26c9e1467')
    models = [get_arcface_info(arcface_sha1), *REGULAR_MODELS]
    forced_models = sys.argv[2:] if mode == 'generate' else ()

    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    with (ONNX_DIR / '.tensorrt.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        commands, revisions, gpu_info = prepare_and_check(falprs_workdir, models, forced_models)
        if not gpu_info:
            return
        if mode == 'plan':
            plan(falprs_workdir, {path.parent.name for path in revisions})
        else:
            generate(falprs_workdir, commands, revisions, gpu_info)


if __name__ == '__main__':
    main()
