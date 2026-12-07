import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def get_next_sample_index(output_path):
    """
    Return the next unused integer sample index across eccentric/, lensed/, and unlensed/
    so resuming generation never overwrites existing .npy files.
    """
    max_id = -1
    for sub in ("eccentric", "lensed", "unlensed"):
        sub_dir = os.path.join(str(output_path), sub)
        if not os.path.exists(sub_dir):
            continue
        for fpath in glob.glob(os.path.join(sub_dir, "*.npy")):
            stem = os.path.basename(fpath).split(".")[0].split("-")[0]
            if stem.isdigit():
                val = int(stem)
                if val > max_id:
                    max_id = val
    return max_id + 1


def resolve_results_csv_path(path_name):
    """Resolve the output directory and matching results/*_parameters.csv path."""
    output_path = Path(path_name)
    if output_path.is_absolute():
        results_dir = output_path.parent / "results"
    else:
        results_dir = Path("results")
    dataset_name = output_path.name
    csv_path = results_dir / f"{dataset_name}_parameters.csv"
    return output_path, results_dir, csv_path


def append_csv_row(csv_path, row):
    """
    Append a single sample's parameter dictionary to `csv_path` in O(1) memory,
    matching existing header order if the CSV already exists.
    """
    if not row:
        return

    cleaned = {k: v for k, v in row.items() if not k.endswith("_saved")}
    csv_path = Path(csv_path)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0

    if file_exists:
        with open(csv_path, "r", newline="") as rf:
            reader = csv.reader(rf)
            fieldnames = next(reader, None) or list(cleaned.keys())
    else:
        fieldnames = list(cleaned.keys())

    with open(csv_path, "a", newline="") as wf:
        writer = csv.DictWriter(wf, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(cleaned)
        wf.flush()


def _run_worker_batch(
    start_index,
    num_samples,
    output_path,
    csv_path,
    write_csv,
    snr_prior,
    snr_min,
    snr_max,
    lnb_mode,
    batch_label,
    summary_file,
):
    """
    Execute a single batch strictly sequentially in this fresh worker process.
    All RNGs (Python, NumPy, Bilby) are initialized from OS entropy (/dev/urandom).
    """
    from threadpoolctl import threadpool_limits
    from tqdm import tqdm

    from gwtorch.modules.gw_utils import (
        create_prior_dict,
        generate_and_save_sample_triplet,
        release_memory,
        reseed_all_unseeded,
        sample_single_prior,
    )

    rng = reseed_all_unseeded()
    priors = create_prior_dict(
        snr_type=snr_prior,
        uniform_snr_tuple=(snr_min, snr_max),
    )

    n_eccentric = 0
    n_lensed = 0
    n_unlensed = 0

    with threadpool_limits(limits=1, user_api="blas"):
        for offset in tqdm(range(num_samples), desc=batch_label):
            sample_num = start_index + offset
            params = sample_single_prior(priors)
            result = generate_and_save_sample_triplet(
                num=sample_num,
                params=params,
                output_path=output_path,
                lnB_mode=lnb_mode,
                rng=rng,
            )
            del params

            if result is not None:
                n_eccentric += int(bool(result.get("eccentric_saved")))
                n_lensed += int(bool(result.get("lensed_saved")))
                n_unlensed += int(bool(result.get("unlensed_saved")))
                if write_csv:
                    append_csv_row(csv_path, result)
            del result

    release_memory()

    if summary_file:
        with open(summary_file, "w") as sf:
            json.dump(
                {
                    "eccentric": n_eccentric,
                    "lensed": n_lensed,
                    "unlensed": n_unlensed,
                },
                sf,
            )

    return n_eccentric, n_lensed, n_unlensed


def run_sequential_dataset_generation(
    num_samples,
    path_name="data",
    snr_prior="powerlaw",
    snr_min=8,
    snr_max=100,
    batch_size=25,
    lnb_mode="match",
    job_id=None,
    write_csv=True,
    num_workers=None,
):
    """
    Coordinator that prepares directories and runs sequential batches one isolated
    subprocess at a time so C/FFTW/TEOBResumS heap memory is 100% reclaimed by the OS
    after every batch without multiprocessing pools or RNG seeding.
    """
    if num_workers is not None and num_workers > 1:
        print(
            "Note: multiprocessing has been removed to prevent RAM exhaustion and "
            "RNG seeding; ignoring --num-workers and running sequentially."
        )

    if num_samples <= 0:
        print("Nothing to generate (--num-samples <= 0).")
        return

    if snr_prior == "uniform":
        print(f"Using uniform SNR prior in the range ({snr_min}, {snr_max}).")

    output_path, results_dir, csv_path = resolve_results_csv_path(path_name)
    for sub in ("eccentric", "lensed", "unlensed"):
        (output_path / sub).mkdir(parents=True, exist_ok=True)
    if write_csv:
        results_dir.mkdir(parents=True, exist_ok=True)

    if job_id is not None:
        if job_id < 1:
            raise ValueError(f"--job-id must be >= 1, got {job_id}")
        init_jump = (job_id - 1) * num_samples
    else:
        init_jump = get_next_sample_index(output_path)

    if batch_size is None or batch_size <= 0:
        batch_size = num_samples

    print(
        f"Generating {num_samples} unseeded samples per class sequentially "
        f"(starting at index {init_jump}, recycling worker subprocess every {batch_size} samples)..."
    )

    repo_root = str(Path(__file__).resolve().parents[2])
    child_env = os.environ.copy()
    existing_pythonpath = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else repo_root
    )
    for thread_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        child_env.setdefault(thread_var, "1")

    total_eccentric = 0
    total_lensed = 0
    total_unlensed = 0
    total_batches = (num_samples + batch_size - 1) // batch_size

    for batch_idx, offset in enumerate(range(0, num_samples, batch_size)):
        current_batch_samples = min(batch_size, num_samples - offset)
        batch_start_index = init_jump + offset
        batch_label = f"Batch {batch_idx + 1}/{total_batches} (idx {batch_start_index})"
        print(f"\nStarting {batch_label}")

        with tempfile.NamedTemporaryFile(mode="w+", suffix=".json", delete=False) as tf:
            summary_path = tf.name

        try:
            cmd = [
                sys.executable,
                "-m",
                "gwtorch.waveform_generation._runner",
                "--start-index",
                str(batch_start_index),
                "--num-samples",
                str(current_batch_samples),
                "--output-path",
                str(output_path),
                "--csv-path",
                str(csv_path),
                "--snr-prior",
                str(snr_prior),
                "--snr-min",
                str(snr_min),
                "--snr-max",
                str(snr_max),
                "--lnb-mode",
                str(lnb_mode),
                "--batch-label",
                batch_label,
                "--summary-file",
                summary_path,
            ]
            if not write_csv:
                cmd.append("--no-write-csv")

            subprocess.run(cmd, env=child_env, check=True)

            if os.path.exists(summary_path) and os.path.getsize(summary_path) > 0:
                with open(summary_path, "r") as sf:
                    counts = json.load(sf)
                total_eccentric += int(counts.get("eccentric", 0))
                total_lensed += int(counts.get("lensed", 0))
                total_unlensed += int(counts.get("unlensed", 0))
        finally:
            if os.path.exists(summary_path):
                try:
                    os.unlink(summary_path)
                except OSError:
                    pass

    print("\nData generation complete!")
    print(f"Saved eccentric: {total_eccentric}, lensed: {total_lensed}, unlensed: {total_unlensed}")


def _worker_cli():
    parser = argparse.ArgumentParser(description="Internal single-batch sequential worker.")
    parser.add_argument("--start-index", type=int, required=True)
    parser.add_argument("--num-samples", type=int, required=True)
    parser.add_argument("--output-path", type=str, required=True)
    parser.add_argument("--csv-path", type=str, required=True)
    parser.add_argument("--no-write-csv", action="store_true")
    parser.add_argument("--snr-prior", type=str, choices=["uniform", "powerlaw"], required=True)
    parser.add_argument("--snr-min", type=float, default=8.0)
    parser.add_argument("--snr-max", type=float, default=100.0)
    parser.add_argument("--lnb-mode", type=str, choices=["match", "ff"], required=True)
    parser.add_argument("--batch-label", type=str, default="Batch")
    parser.add_argument("--summary-file", type=str, default=None)
    args = parser.parse_args()

    _run_worker_batch(
        start_index=args.start_index,
        num_samples=args.num_samples,
        output_path=args.output_path,
        csv_path=args.csv_path,
        write_csv=not args.no_write_csv,
        snr_prior=args.snr_prior,
        snr_min=args.snr_min,
        snr_max=args.snr_max,
        lnb_mode=args.lnb_mode,
        batch_label=args.batch_label,
        summary_file=args.summary_file,
    )


if __name__ == "__main__":
    _worker_cli()
