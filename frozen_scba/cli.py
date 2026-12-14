"""Command-line frontends for calculation, status and plots."""

import argparse
import json
import os
from pathlib import Path

from .archive import make_directory, run_archive
from .config import load_config, read_json
from .sweep import run_sweep, sweep_configs


def output_root():
    return Path(os.environ.get("FROZEN_SCBA_OUTPUT", Path.home() / "frozen-scba-runs"))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="frozen-scba", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, summary in (
        ("run", "Solve one versioned physical configuration"),
        ("sweep", "Solve a Cartesian parameter sweep"),
    ):
        command = commands.add_parser(name, help=summary)
        command.add_argument("config", type=Path)
        command.add_argument("--output-root", type=Path, default=output_root())
        if name == "sweep":
            command.add_argument("--workers", type=int, default=1)
    status = commands.add_parser("status", help="Show the status of a run or sweep")
    status.add_argument("directory", type=Path)
    scalar = commands.add_parser("plot", help="Plot archived scalar traces")
    scalar.add_argument("directory", type=Path)
    scalar.add_argument("--output", type=Path)
    compare = commands.add_parser("compare", help="Compare two or more archived runs")
    compare.add_argument("directories", nargs="+", type=Path)
    compare.add_argument("--output", type=Path, required=True)
    maps = commands.add_parser("maps", help="Evaluate and plot energy–time maps from a run")
    maps.add_argument("directory", type=Path)
    maps.add_argument("--max-times", type=int, default=201)
    maps.add_argument("--max-energies", type=int, default=601)

    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            config, settings = load_config(args.config)
            print(run_archive(config, settings, args.output_root))
        elif args.command == "sweep":
            spec, base, configs = sweep_configs(args.config)
            directory, summary = run_sweep(
                configs, args.output_root, workers=args.workers,
                manifest=dict(specification=spec, base_config=base),
            )
            print(directory)
            return int(summary["state"] != "complete")
        elif args.command == "status":
            print(json.dumps(read_json(args.directory / "status.json"), indent=2))
        elif args.command == "plot":
            from .plots import plot_scalar

            print(plot_scalar(args.directory, args.output or args.directory / "scalars.png"))
        elif args.command == "compare":
            from .plots import plot_comparison

            if len(args.directories) < 2:
                parser.error("compare requires at least two runs")
            print(plot_comparison(args.directories, args.output))
        elif args.command == "maps":
            from .maps import energy_time_maps, save_maps
            from .plots import plot_maps

            data, info = energy_time_maps(args.directory, max_times=args.max_times,
                                          max_energies=args.max_energies)
            directory = make_directory(args.directory / "maps", "energy_time")
            save_maps(directory, data, info)
            plot_maps(directory, data, info)
            print(directory)
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
