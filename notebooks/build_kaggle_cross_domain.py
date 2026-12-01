"""Build one Kaggle notebook per cross-domain backbone and training seed."""

from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path
from textwrap import dedent, wrap
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / 'notebooks/kaggle_cross_domain_runs'
BACKBONES = {'bert': 'BERT Base', 'newsbert': 'NewsBERT', 'biomedbert': 'BiomedBERT'}
SEEDS = (42, 43, 44, 45, 46)

# These public files were verified byte-for-byte against the inputs used locally.
RAW_GITHUB = 'https://raw.githubusercontent.com'
REMATCHING_REV = 'ncmanh-uet/RE-Matching/d1caee97d58c35d8f7ac88915758bbe9600e7c7b'
FEWREL_REV = 'thunlp/FewRel/278a2315d2138810a379cd8d5718914dc56e2582'
DATA_SOURCES = [
    ('data/fewrel/fewrel_dataset.json', REMATCHING_REV, '85c2595bf743c203c22e78868f5a9f309ad726aa27c36e804554d99461736e19'),
    ('data/val_nyt.json', FEWREL_REV, 'b519adc61a2bab0f05178e33a3cd8f284338b635629493e9e09616ba81bb428e'),
    ('data/val_pubmed.json', FEWREL_REV, 'fc0f13b534f6664fe0d8aec231d7590313bc6510d00dbc1b6746147f6a2b46e6'),
]
SOURCE_FILES = [
    'requirements.txt', 'prepare_cross_domain.py', 'model/cross_domain.py', 'model/train.py',
    'model/model.py', 'model/runtime.py', 'model/data_process.py', 'model/entity_spans.py',
    'model/evaluation.py', 'model/error_analysis.py',
    'data/fewrel/relation_description/relation_description_addsynonym_processed.json',
    'data/wikizsl/relation_description/relation_description_addsynonym_processed.json',
]

DEPENDENCIES = '''
if sys.version_info < (3, 12):
    raise RuntimeError(f"Cần Python 3.12 trở lên. Phiên bản hiện tại là {sys.version.split()[0]}.")

gpu_probe = (
    "import torch; "
    "assert torch.cuda.is_available(), 'Chon GPU trong Advanced Options cua Save & Run All'; "
    "print(torch.__version__)"
)
torch_version = subprocess.check_output([sys.executable, "-c", gpu_probe], text=True).strip()
workspace = TemporaryDirectory(prefix="rematching-cross-domain-")
scratch = Path(workspace.name)
source = scratch / "source"
prepared = scratch / "prepared"

with ZipFile(BytesIO(b64decode(SOURCE_ARCHIVE))) as archive:
    archive.extractall(source)

constraint = scratch / "torch-constraint.txt"
constraint.write_text(f"torch=={torch_version}\\n", encoding="utf-8")
subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(source / "requirements.txt"),
                "-c", str(constraint)], check=True)
subprocess.run([sys.executable, "-c", gpu_probe], check=True)
'''

PREPARE_DATA = '''
def download_input(relative_path, url, expected_sha256):
    target = source / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and sha256(target.read_bytes()).hexdigest() == expected_sha256:
        return
    incoming = target.with_suffix(".part")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=60) as response, incoming.open("wb") as stream:
                copyfileobj(response, stream)
            if sha256(incoming.read_bytes()).hexdigest() != expected_sha256:
                raise ValueError(f"SHA-256 không khớp cho {relative_path}")
            incoming.replace(target)
            return
        except (OSError, ValueError) as error:
            incoming.unlink(missing_ok=True)
            if attempt == 2:
                raise RuntimeError(f"Không tải được {relative_path}. Kiểm tra Internet trên Kaggle.") from error
            sleep(2 ** attempt)

for entry in DATA_SOURCES:
    download_input(*entry)

# Keep the full seed manifest so the saved outputs can be combined across notebooks.
subprocess.run([sys.executable, "-u", "prepare_cross_domain.py", "--output", str(prepared)],
               cwd=source, check=True)
'''

RUN_EXPERIMENT = '''
subprocess.run([sys.executable, "-u", "model/cross_domain.py", "--data", str(prepared),
                "--output", str(OUTPUT), "--device", "cuda", "--backbones", BACKBONE, "--seeds", str(SEED),
                "--epochs", str(EPOCHS), "--batch-size", str(BATCH_SIZE),
                "--eval-batch-size", str(EVAL_BATCH_SIZE)], cwd=source, check=True)

run_dir = OUTPUT / BACKBONE / f"seed_{SEED}"
if not (run_dir / "best_dev.pt").is_file() or not (run_dir / "demo_m5.json").is_file():
    raise RuntimeError("Thiếu checkpoint hoặc dữ liệu demo.")
print("Checkpoint", run_dir / "best_dev.pt")
print("Kết quả 9 cấu hình", OUTPUT / "results.csv")
print("Demo m=5", run_dir / "demo_m5.json")
workspace.cleanup()
'''


def source_archive():
    buffer = BytesIO()
    with ZipFile(buffer, 'w') as archive:
        for filename in SOURCE_FILES:
            archive.writestr(ZipInfo(filename), (ROOT / filename).read_bytes(), compress_type=ZIP_DEFLATED)
    return b64encode(buffer.getvalue()).decode('ascii')


def cell(cell_id, cell_type, source):
    result = dict(id=cell_id, cell_type=cell_type, metadata={}, source=dedent(source).strip().splitlines(keepends=True))
    if cell_type == 'code':
        compile(''.join(result['source']), cell_id, 'exec')
        result.update(execution_count=None, outputs=[])
    return result


def build_notebook(backbone, seed, archive):
    title = f'RE-Matching Cross-Domain {BACKBONES[backbone]} Seed {seed}'
    intro = f'''
    # {title}

    Chạy một lượt train FewRel với 75 quan hệ và chọn checkpoint theo F1 trên 5 quan hệ dev.
    Sau đó đánh giá cùng checkpoint trên NYT `m=2,5,10,15,25` và PubMed `m=2,5,8,10`.

    Sau khi import, kiểm tra **Internet** và **GPU** cho phiên chạy rồi chọn **Save Version → Save & Run All**.
    Notebook tự tải dữ liệu công khai đã ghim phiên bản.

    Kết quả lưu trong `/kaggle/working/cross_domain`, gồm CSV, `best_dev.pt` và `demo_m5.json` của seed này.
    '''
    config = f'''
    from base64 import b64decode
    from hashlib import sha256
    from io import BytesIO
    from pathlib import Path
    from shutil import copyfileobj
    import subprocess
    import sys
    from tempfile import TemporaryDirectory
    from time import sleep
    from urllib.request import urlopen
    from zipfile import ZipFile

    BACKBONE = {backbone!r}
    SEED = {seed}
    EPOCHS = 5
    BATCH_SIZE = 128
    EVAL_BATCH_SIZE = 32
    OUTPUT = Path("/kaggle/working/cross_domain")
    '''
    downloads = tuple((path, f'{RAW_GITHUB}/{revision}/{path}', digest) for path, revision, digest in DATA_SOURCES)
    bootstrap = '# Snapshot of the RE-Matching Python files, requirements and relation descriptions.\n'
    bootstrap += 'DATA_SOURCES = (\n' + ''.join(f'    {entry!r},\n' for entry in downloads) + ')\n\n'
    bootstrap += 'SOURCE_ARCHIVE = (\n' + ''.join(f'    {line!r}\n' for line in wrap(archive, 100)) + ')'
    sources_cell = cell('source', 'code', bootstrap)
    sources_cell['metadata']['jupyter'] = {'source_hidden': True}
    return dict(
        cells=[cell('intro', 'markdown', intro), cell('config', 'code', config), sources_cell,
               cell('environment', 'code', DEPENDENCIES), cell('data', 'code', PREPARE_DATA),
               cell('run', 'code', RUN_EXPERIMENT)],
        metadata=dict(title=title, kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                      language_info=dict(name='python'), kaggle=dict(accelerator='gpu', isInternetEnabled=True)),
        nbformat=4, nbformat_minor=5,
    )


def main():
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    archive = source_archive()
    notebooks = []
    for backbone in BACKBONES:
        for seed in SEEDS:
            path = NOTEBOOKS / f'cross_domain_{backbone}_seed_{seed}.ipynb'
            path.write_text(json.dumps(build_notebook(backbone, seed, archive), ensure_ascii=False, indent=1) + '\n',
                            encoding='utf-8')
            notebooks.append(path)

    output = ROOT / 'outputs/kaggle_cross_domain_notebooks.zip'
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'w') as bundle:
        for path in notebooks:
            bundle.writestr(ZipInfo(path.name), path.read_bytes(), compress_type=ZIP_DEFLATED)
    print(f'Wrote {len(notebooks)} notebooks and {output}')


if __name__ == '__main__':
    main()
