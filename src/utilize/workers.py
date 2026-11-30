"""Launch isolated JSON workers and validate their results before use."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def launch_json_workers(execute_file, command_args, data, devices, cache_folder):
    if not data:
        return []
    if not devices or any(not str(device).strip() for device in devices):
        raise ValueError("At least one GPU device must be specified")

    root = Path(__file__).resolve().parents[2]
    script = Path(execute_file)
    if not script.is_absolute():
        script = root / script
    cache_root = Path(cache_folder).expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f"{script.stem}-", dir=cache_root))
    shard_size = (len(data) + len(devices) - 1) // len(devices)
    workers = []
    try:
        for index, device in enumerate(devices):
            shard = data[index * shard_size:(index + 1) * shard_size]
            if not shard:
                break
            input_file = run_dir / f"input.{index}.json"
            output_file = run_dir / f"output.{index}.json"
            log_file = run_dir / f"worker.{index}.log"
            input_file.write_text(json.dumps(shard, ensure_ascii=False), encoding="utf-8")
            arguments = dict(command_args, input_file=str(input_file), output_file=str(output_file))
            command = [sys.executable, "-u", str(script)]
            for key, value in arguments.items():
                command.extend([f"--{key}", str(value)])
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(device)
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root), env.get("PYTHONPATH")]))
            with log_file.open("w", encoding="utf-8") as log:
                process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            workers.append((process, shard, output_file, log_file))

        failures = []
        for process, _, _, log_file in workers:
            returncode = process.wait()
            if returncode != 0:
                failures.append(f"exit {returncode}, log: {log_file}")
        if failures:
            raise RuntimeError("Worker failed: " + "; ".join(failures))

        results = []
        for _, shard, output_file, log_file in workers:
            if not output_file.is_file():
                raise RuntimeError(f"Worker produced no output: {output_file}; log: {log_file}")
            with output_file.open(encoding="utf-8") as stream:
                outputs = json.load(stream)
            if not isinstance(outputs, list) or len(outputs) != len(shard):
                raise ValueError(f"Worker output count does not match its input: {output_file}")
            for row, output in zip(shard, outputs):
                if not isinstance(output, dict):
                    raise ValueError(f"Worker output must contain JSON objects: {output_file}")
                for key in ("query_id", "sample_id"):
                    if key in row and (key not in output or output[key] != row[key]):
                        raise ValueError(f"Worker output {key} does not match its input: {output_file}")
            results.extend(outputs)
        return results
    finally:
        for process, _, _, _ in workers:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
