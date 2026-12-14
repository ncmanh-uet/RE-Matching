"""Generate self-contained Kaggle notebooks from the repository's training code."""

from base64 import b64encode
import io
import json
from pathlib import Path
from textwrap import dedent, wrap
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = [
    "prepare_retacred.py", "requirements.txt", "model/train.py", "model/data_process.py",
    "model/evaluation.py", "model/model.py", "model/runtime.py", "model/cross_domain.py",
    "model/error_analysis.py", "model/entity_spans.py",
]


def source_bundle():
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for path in SOURCE_FILES:
            archive.writestr(path, (ROOT / path).read_text(encoding="utf-8"))
    return b64encode(buffer.getvalue()).decode("ascii")


def cell(text, name, kind="code", **metadata):
    result = dict(cell_type=kind, id=name, source=dedent(text).strip().splitlines(keepends=True), metadata=metadata)
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def notebook(m, bundle):
    intro = cell(f"""
        # RE-Matching trên Re-TACRED · m = {m}

        Bật **GPU** và **Internet** trong Kaggle rồi chọn **Run All**. Notebook chứa
        mã nguồn cần thiết và tải dữ liệu từ bản KnowPrompt đã ghim commit.

        - Bỏ `no_relation` khỏi ba tệp nguồn, gộp các mẫu còn lại rồi chia theo **nhãn quan hệ**.
        - Mỗi split có **{39 - 5 - m} train / 5 dev / {m} test**. Các tập nhãn rời nhau.
        - Mặc định chạy năm split (40–44), train 5 epoch với seed train 42.
        - Mỗi lượt fine-tune từ BERT Base. Chọn checkpoint theo F1 dev, sau đó chấm test bằng checkpoint đó.
        - Batch train mặc định 32, batch đánh giá 16 để giảm VRAM trên Kaggle. Các cấu hình batch được lưu riêng.
        - `SMOKE_STEPS = 1` dùng để thử đường chạy. Kết quả smoke nằm ở thư mục riêng.
        """, "overview", "markdown")
    config = cell(f"""
        from pathlib import Path
        import csv
        import hashlib
        import json
        import statistics
        import subprocess
        import sys

        M = {m}
        SPLIT_SEEDS = (40, 41, 42, 43, 44)
        TRAIN_SEED = 42
        EPOCHS = 5
        BATCH_SIZE = 32
        EVAL_BATCH_SIZE = 16
        SMOKE_STEPS = None
        WORK = Path("/kaggle/working").resolve()
        RAW_DIR = WORK / "retacred_knowprompt"
        SOURCE_DIR = WORK / f"retacred_source_m{{M}}"
        RUN_MODE = "full" if SMOKE_STEPS is None else f"smoke_{{SMOKE_STEPS}}"
        OUTPUT = WORK / f"retacred_m{{M}}" / f"{{RUN_MODE}}_b{{BATCH_SIZE}}_eval{{EVAL_BATCH_SIZE}}"

        assert tuple(SPLIT_SEEDS) and len(set(SPLIT_SEEDS)) == len(SPLIT_SEEDS)
        assert BATCH_SIZE > 0 and EVAL_BATCH_SIZE > 0
        assert sys.version_info >= (3, 12)
        """, "configuration")
    packed = "\n".join(f'    "{line}"' for line in wrap(bundle, 100))
    bootstrap = cell("""
        from base64 import b64decode
        from io import BytesIO
        from zipfile import ZipFile

        # Snapshot of the repo source. Regenerate with notebooks/build_kaggle_retacred.py.
        SNAPSHOT = (
        __PAYLOAD__
        )
        source_bytes = b64decode(SNAPSHOT)
        source_sha256 = hashlib.sha256(source_bytes).hexdigest()
        with ZipFile(BytesIO(source_bytes)) as archive:
            archive.extractall(SOURCE_DIR)
        subprocess.run([sys.executable, "-m", "pip", "install", "-r",
                        str(SOURCE_DIR / "requirements.txt")], check=True)
        subprocess.run([sys.executable, "-c",
                        "import torch; assert torch.cuda.is_available(), 'Enable GPU in Kaggle'"],
                       check=True)
        """, "source-and-dependencies", jupyter={"source_hidden": True})
    bootstrap["source"] = "".join(bootstrap["source"]).replace("__PAYLOAD__", packed).splitlines(keepends=True)
    prep = cell("""
        prepared = OUTPUT / "prepared"
        subprocess.run([sys.executable, str(SOURCE_DIR / "prepare_retacred.py"),
                        "--raw", str(RAW_DIR), "--output", str(prepared), "--m", str(M),
                        "--splits", *map(str, SPLIT_SEEDS)], check=True)

        def read_json(path):
            return json.loads(path.read_text(encoding="utf-8"))

        protocol = read_json(prepared / "manifest.json")
        config = dict(protocol=protocol, source_sha256=source_sha256, train_seed=TRAIN_SEED,
                      epochs=EPOCHS, batch_size=BATCH_SIZE, eval_batch_size=EVAL_BATCH_SIZE,
                      smoke_steps=SMOKE_STEPS)
        manifest = OUTPUT / "run_config.json"
        if manifest.exists() and read_json(manifest) != config:
            raise ValueError("Cấu hình khác lượt trước. Hãy đổi thư mục OUTPUT.")
        manifest.write_text(json.dumps(config, indent=2), encoding="utf-8")
        for seed in SPLIT_SEEDS:
            info = read_json(prepared / f"split_{seed}" / "manifest.json")
            print(f"Split {seed}", info["sizes"])
        """, "prepare-splits")
    run = cell("""
        def run_one(seed):
            split = prepared / f"split_{seed}"
            run_dir = OUTPUT / f"split_{seed}"
            result = run_dir / "training.json"
            if result.is_file() and (run_dir / "best_dev.pt").is_file():
                print(f"Split {seed}: dùng kết quả đã hoàn thành")
                return
            run_dir.mkdir(parents=True, exist_ok=True)
            options = [
                "--prepared-split", str(split), "--unseen", str(M), "--rel_split_seed", str(seed),
                "--seed", str(TRAIN_SEED), "--epochs", str(EPOCHS), "--batch_size", str(BATCH_SIZE),
                "--eval_batch_size", str(EVAL_BATCH_SIZE), "--device", "cuda:0", "--ckpt_dir", str(run_dir),
            ]
            if SMOKE_STEPS is not None:
                options += ["--max_steps", str(SMOKE_STEPS)]
            out_of_memory = False
            with (run_dir / "train.log").open("w", encoding="utf-8") as log, subprocess.Popen(
                [sys.executable, "-u", str(SOURCE_DIR / "model" / "train.py"), *options],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
            ) as process:
                for message in process.stdout:
                    log.write(message)
                    print(message, end="")
                    out_of_memory |= "CUDA out of memory" in message
                if process.wait():
                    if out_of_memory:
                        raise RuntimeError(
                            f"Split {seed} hết VRAM. Giảm BATCH_SIZE hoặc EVAL_BATCH_SIZE trong cell cấu hình "
                            f"rồi chạy lại. Xem {run_dir / 'train.log'}."
                        )
                    raise RuntimeError(f"Split {seed} thất bại. Xem {run_dir / 'train.log'}.")

        def export():
            rows = []
            for seed in SPLIT_SEEDS:
                path = OUTPUT / f"split_{seed}" / "training.json"
                if path.is_file():
                    result = read_json(path)
                    result_test = result["test"]
                    rows.append(dict(m=M, split=seed, best_epoch=result["best_dev"]["epoch"],
                                     dev_f1=result["best_dev"]["f1"], test_examples=result_test["examples"],
                                     **{k: result_test[k] for k in ("precision", "recall", "f1")}))
            if not rows:
                return
            with (OUTPUT / "results.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            summary = dict(m=M, completed_runs=len(rows), expected_runs=len(SPLIT_SEEDS))
            for metric in ("precision", "recall", "f1"):
                values = [100 * row[metric] for row in rows]
                summary[f"{metric}_mean_pct"] = statistics.mean(values)
                summary[f"{metric}_std_pct"] = statistics.stdev(values) if len(values) > 1 else None
            (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            return summary

        for split_seed in SPLIT_SEEDS:
            try:
                run_one(split_seed)
            finally:
                export()
        """, "train-and-test")
    finish = cell("""
        print(json.dumps(export(), indent=2))
        print("Outputs:", OUTPUT)
        """, "summary")
    return dict(nbformat=4, nbformat_minor=5,
                metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                              language_info=dict(name="python"), kaggle=dict(accelerator="gpu", isInternetEnabled=True)),
                cells=[intro, config, bootstrap,
                       cell("## Tải, lọc và chia dữ liệu", "prepare-heading", "markdown"), prep,
                       cell("## Huấn luyện, chọn checkpoint và chấm test", "train-heading", "markdown"), run,
                       cell("## Kết quả\n\n`results.csv` dùng thang 0–1. `summary.json` dùng phần trăm.", "results-heading", "markdown"),
                       finish])


if __name__ == "__main__":
    bundle = source_bundle()
    for m in (5, 10, 15):
        path = ROOT / "notebooks" / f"kaggle_retacred_m{m}.ipynb"
        path.write_text(json.dumps(notebook(m, bundle), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
