"""Cartesian sweeps using the same run archive as the single-point command."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from itertools import product

from .archive import make_directory, run_archive, utc_now, write_json
from .config import read_json, resolve_config


def sweep_configs(path):
    spec = read_json(path)
    if not isinstance(spec, dict) or set(spec) != {"schema_version", "base_config", "parameters"}:
        raise ValueError("Sweep requires schema_version, base_config, and parameters")
    if type(spec["schema_version"]) is not int or spec["schema_version"] != 1:
        raise ValueError("Sweep schema_version must be 1")
    if not isinstance(spec["base_config"], str):
        raise ValueError("base_config must be a path relative to the sweep file or an absolute path")
    base = read_json(path.parent / spec["base_config"])
    axes = spec["parameters"]
    if not isinstance(axes, dict) or not axes:
        raise ValueError("parameters must be a nonempty object mapping field paths to value lists")
    paths = [name.split(".") for name in axes]
    if any(not isinstance(values, list) or not values for values in axes.values()):
        raise ValueError("Each sweep parameter must have a nonempty list")
    configs = []
    for values in product(*axes.values()):
        config = deepcopy(base)
        for parts, value in zip(paths, values):
            section = config
            for part in parts[:-1]:
                if not isinstance(section, dict) or part not in section:
                    raise ValueError(f"Unknown sweep field {'.'.join(parts)}")
                section = section[part]
            if not isinstance(section, dict) or parts[-1] not in section or isinstance(section[parts[-1]], dict):
                raise ValueError(f"Sweep field {'.'.join(parts)} must be a leaf in base_config")
            section[parts[-1]] = value
        configs.append(config)
    return spec, base, configs


def _point(config, directory):
    try:
        return dict(state="complete", archive=run_archive(config, resolve_config(config), directory).name)
    except Exception as exc:
        return dict(state="failed", error=str(exc))


def run_sweep(configs, output_root, *, workers=1, manifest=None, continue_on_failure=True):
    if workers < 1 or not configs:
        raise ValueError("A sweep requires at least one worker and one configuration")
    for config in configs:
        resolve_config(config)
    directory = make_directory(output_root, "sweep")
    if manifest is not None:
        write_json(directory / "sweep.json", manifest)
    started = utc_now()
    outcomes = [None] * len(configs)

    def status(state):
        summary = dict(state=state, total=len(configs), started_utc=started, updated_utc=utc_now(),
                       completed=sum(row is not None and row["state"] == "complete" for row in outcomes),
                       failed=sum(row is not None and row["state"] == "failed" for row in outcomes),
                       points=outcomes)
        write_json(directory / "status.json", summary)
        return summary

    def record(index, outcome):
        outcomes[index] = outcome
        status("running")
        return outcome["state"] == "failed"

    status("running")
    try:
        if workers == 1 or not continue_on_failure:
            for index, config in enumerate(configs):
                if record(index, _point(config, directory)) and not continue_on_failure:
                    break
        else:
            with ProcessPoolExecutor(max_workers=min(workers, len(configs))) as pool:
                futures = {pool.submit(_point, config, directory): i for i, config in enumerate(configs)}
                for future in as_completed(futures):
                    record(futures[future], future.result())
    except BaseException as exc:
        status("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed")
        raise
    failed = any(row is not None and row["state"] == "failed" for row in outcomes)
    return directory, status("failed" if failed else "complete")
