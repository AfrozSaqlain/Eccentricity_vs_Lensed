import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import argparse
from gwtorch.waveform_generation._runner import run_sequential_dataset_generation


def generate_sample(args):
    """
    Generate and save one unseeded sample triplet (eccentric, lensed, unlensed)
    using fitting-factor-based lnB estimation.
    """
    num, params, output_path = args[:3]
    from gwtorch.modules.gw_utils import generate_and_save_sample_triplet

    return generate_and_save_sample_triplet(
        num=num,
        params=params,
        output_path=output_path,
        lnB_mode="ff",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Sequentially generate unseeded Q-transform training dataset (fitting-factor lnB)."
    )
    parser.add_argument("--num-samples", type=int, required=True)
    parser.add_argument(
        "--snr-prior",
        type=str,
        choices=["uniform", "powerlaw"],
        default="powerlaw",
        help="Prior distribution for sampling SNR. Default is powerlaw.",
    )
    parser.add_argument(
        "--snr-min",
        type=float,
        default=8.0,
        help="Minimum SNR when --snr-prior is uniform. Default is 8.",
    )
    parser.add_argument(
        "--snr-max",
        type=float,
        default=100.0,
        help="Maximum SNR when --snr-prior is uniform. Default is 100.",
    )
    parser.add_argument(
        "--path-name",
        type=str,
        default="data",
        help='Directory path to save the generated data. Default is "data".',
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=25,
        help=(
            "Number of sequential samples per isolated worker subprocess before "
            "recycling the process to return all C/FFTW memory to the OS. Default is 25."
        ),
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help=argparse.SUPPRESS,
    )

    args = parser.parse_args()

    run_sequential_dataset_generation(
        num_samples=args.num_samples,
        path_name=args.path_name,
        snr_prior=args.snr_prior,
        snr_min=args.snr_min,
        snr_max=args.snr_max,
        batch_size=args.batch_size,
        lnb_mode="ff",
        job_id=None,
        write_csv=True,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
