"""CPU tests for the real pipeline functions, without loading model weights."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.utilize.workers import launch_json_workers


def load_source(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Only the external inference/ranking packages are replaced. All repository
# functions, including JSON serialization and subprocess orchestration, are real.
vllm_stub = ModuleType("vllm")
vllm_stub.LLM = Mock()
vllm_stub.SamplingParams = lambda **kwargs: SimpleNamespace(**kwargs)
with patch.dict(sys.modules, {"vllm": vllm_stub, "pytrec_eval": ModuleType("pytrec_eval")}):
    rank = load_source("pipeline_rank", "src/prepare/rank.py")
    evaluation_worker = load_source("pipeline_evaluation_worker", "src/_evaluate.py")
    evaluation = load_source("pipeline_evaluation", "src/evaluate.py")
sampling = load_source("pipeline_sampling", "src/prepare/sampling.py")


WORKER = '''import argparse, json, os, sys
parser = argparse.ArgumentParser()
parser.add_argument('--input_file')
parser.add_argument('--output_file')
parser.add_argument('--mode', default='ok')
args, _ = parser.parse_known_args()
data = json.load(open(args.input_file))
if args.mode == 'fail':
    print('intentional worker failure')
    sys.exit(7)
if args.mode == 'missing':
    sys.exit(0)
result = [dict(row, response='answer', device=os.environ['CUDA_VISIBLE_DEVICES']) for row in data]
if args.mode == 'short':
    result = result[:-1]
if args.mode == 'query':
    result[0]['query_id'] = 'wrong-query'
if args.mode == 'sample':
    result[0]['sample_id'] = -1
json.dump(result, open(args.output_file, 'w'))
'''


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.worker = self.folder / "worker with spaces.py"
        self.worker.write_text(WORKER)
        self.cache = self.folder / "new cache"

    def run_workers(self, mode="ok", data=None, devices=None):
        return launch_json_workers(
            str(self.worker), {"mode": mode},
            data if data is not None else [{"query_id": "q1", "sample_id": 0}],
            devices if devices is not None else ["0"], str(self.cache),
        )

    def test_workers_preserve_order_and_skip_empty_shards(self):
        data = [{"query_id": f"q{i}", "sample_id": i} for i in range(2)]
        results = self.run_workers(data=data, devices=["4", "7", "9"])
        self.assertEqual([row["query_id"] for row in results], ["q0", "q1"])
        self.assertEqual([row["device"] for row in results], ["4", "7"])
        run_dir, = self.cache.iterdir()
        self.assertEqual(len(list(run_dir.glob("input.*.json"))), 2)
        self.assertEqual(self.run_workers(data=[], devices=[]), [])

    def test_launches_use_distinct_directories(self):
        self.run_workers()
        previous, = self.cache.iterdir()
        (previous / "output.0.json").write_text('[{"query_id": "stale", "response": "stale"}]')
        results = self.run_workers()
        self.assertEqual(results[0]["query_id"], "q1")
        self.assertEqual(len(list(self.cache.iterdir())), 2)

    def test_failed_worker_cannot_reuse_a_previous_output(self):
        self.run_workers()
        with self.assertRaisesRegex(RuntimeError, "exit 7"):
            self.run_workers("fail")
        logs = [path.read_text() for path in self.cache.glob("*/worker.0.log")]
        self.assertTrue(any("intentional worker failure" in log for log in logs))

    def test_missing_or_misaligned_results_are_rejected(self):
        for mode, error, message in (
            ("missing", RuntimeError, "no output"),
            ("short", ValueError, "count"),
            ("query", ValueError, "query_id"),
            ("sample", ValueError, "sample_id"),
        ):
            with self.subTest(mode=mode), self.assertRaisesRegex(error, message):
                self.run_workers(mode)

    def test_nonempty_input_requires_devices(self):
        with self.assertRaisesRegex(ValueError, "device"):
            self.run_workers(devices=[])

    def test_scripts_find_repository_imports_outside_the_checkout(self):
        (self.folder / "vllm.py").write_text("class LLM: pass\nclass SamplingParams: pass\n")
        (self.folder / "pytrec_eval.py").write_text("")
        environment = dict(os.environ, PYTHONPATH=str(self.folder), PYTHONDONTWRITEBYTECODE="1")
        for script in ("src/prepare/rank.py", "src/_evaluate.py", "src/evaluate.py"):
            with self.subTest(script=script):
                result = subprocess.run(
                    [sys.executable, str(ROOT / script), "--help"],
                    cwd=self.folder, env=environment, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout)

    def test_both_public_launchers_use_the_validated_worker(self):
        real_popen = subprocess.Popen

        def use_test_worker(command, **kwargs):
            command = list(command)
            command[2] = str(self.worker)
            return real_popen(command, **kwargs)

        data = [{"query_id": "q1", "sample_id": 1}]
        with patch("src.utilize.workers.subprocess.Popen", side_effect=use_test_worker):
            with patch.object(evaluation, "global_log", str(self.cache)):
                self.assertEqual(evaluation.launch_command("some model", data, ["0", "1"]), ["answer"])
            arguments = {"model_name": "some model"}
            results = sampling.launch_command("./src/prepare/entropy.py", arguments, data, ["0"], str(self.cache))
        self.assertEqual(results[0]["sample_id"], 1)
        self.assertEqual(arguments, {"model_name": "some model"})

    def test_rank_and_evaluation_use_their_models_chat_token_ids(self):
        for module, prompt_field in ((rank, "prompt"), (evaluation_worker, "instruction")):
            with self.subTest(worker=module.__name__):
                tokenizer = Mock()
                tokenizer.apply_chat_template.return_value = [1, 101, 202, 303]
                llm = Mock()
                llm.get_tokenizer.return_value = tokenizer
                llm.generate.return_value = [SimpleNamespace(outputs=[SimpleNamespace(text="answer", cumulative_logprob=-0.5)])]
                input_file, output_file = self.folder / "input.json", self.folder / "output.json"
                input_file.write_text(json.dumps([{"query_id": "q1", prompt_field: "question"}]))
                args = ["worker", "--model_name", "model", "--input_file", str(input_file), "--output_file", str(output_file)]
                with patch.object(module, "LLM", return_value=llm), patch.object(sys, "argv", args), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}):
                    module.launch()
                tokenizer.apply_chat_template.assert_called_once_with(
                    [{"role": "user", "content": "question"}], tokenize=True, add_generation_prompt=True,
                    return_dict=False,
                )
                self.assertEqual(llm.generate.call_args.kwargs["prompts"], [{"prompt_token_ids": [1, 101, 202, 303]}])
                self.assertEqual(json.loads(output_file.read_text())[0]["query_id"], "q1")

    def test_offpolicy_honors_custom_permutation_and_reuses_it(self):
        data_file = self.folder / "data.json"
        data_file.write_text(json.dumps([{
            "query_id": "q1", "question": "question", "answer": "answer",
            "positive": [], "retrieval": ["document 1", "document 2"],
        }]))
        output = self.folder / "results"
        permutation = self.folder / "custom" / "chosen.json"
        args = ["run.py", "--data_path", str(data_file), "--output_folder", str(output), "--permutation", str(permutation)]

        def worker(execute_file, command_args, data, devices, cache_folder):
            if execute_file.endswith("rank.py"):
                return [{"query_id": row["query_id"], "outputs": [{"text": "[2] > [1]", "cumulative_logprob": -0.5}]} for row in data]
            return [{"query_id": row["query_id"], "sample_id": row["sample_id"], "log_probs": 1.25} for row in data]

        with patch.object(sys, "argv", args), patch.object(sampling, "launch_command", side_effect=worker) as launch:
            sampling.offpolicy()
            self.assertTrue(permutation.is_file())
            self.assertFalse((output / "permutation.json").exists())
            self.assertEqual(launch.call_count, 2)
            launch.reset_mock()
            sampling.offpolicy()
            self.assertEqual(launch.call_count, 1)
            self.assertTrue(launch.call_args.kwargs["execute_file"].endswith("entropy.py"))
        reward_file, = output.glob("permutation_reward.*.json")
        self.assertEqual(json.loads(reward_file.read_text())[0]["log_probs"], 1.25)

    def test_cached_permutations_cannot_cross_data_slices(self):
        data_file = self.folder / "data.json"
        data_file.write_text(json.dumps([
            {"query_id": query_id, "question": query_id, "answer": "answer",
             "positive": [], "retrieval": ["document 1", "document 2"]}
            for query_id in ("q0", "q1")
        ]))
        output = self.folder / "results"

        def worker(execute_file, command_args, data, devices, cache_folder):
            if execute_file.endswith("rank.py"):
                return [{"query_id": row["query_id"], "outputs": [{"text": "[2] > [1]", "cumulative_logprob": -0.5}]} for row in data]
            return [{"query_id": row["query_id"], "sample_id": row["sample_id"], "log_probs": 1.25} for row in data]

        args = ["run.py", "--data_path", str(data_file), "--output_folder", str(output)]
        with patch.object(sampling, "launch_command", side_effect=worker) as launch:
            with patch.object(sys, "argv", args + ["--left", "0", "--right", "1"]):
                sampling.offpolicy()
            launch.reset_mock()
            with patch.object(sys, "argv", args + ["--left", "1", "--right", "2"]):
                with self.assertRaisesRegex(ValueError, "unexpected query_id='q0'.*new --permutation"):
                    sampling.offpolicy()
            launch.assert_not_called()
        self.assertFalse((output / "permutation_reward.device-num=2.1.2.json").exists())

    def test_cached_permutations_require_same_candidates_question_and_answer(self):
        data_file = self.folder / "data.json"
        original = {"query_id": "q1", "question": "question", "answer": "answer",
                    "positive": [], "retrieval": ["document 1", "document 2"]}
        permutation = self.folder / "custom.json"
        permutation.write_text(json.dumps([{
            "query_id": "q1", "question": "question", "answer": "answer",
            "candidate": ["document 1", "document 2"], "sample_id": 0, "text": "[2] > [1]",
        }]))
        args = ["run.py", "--data_path", str(data_file), "--output_folder", str(self.folder / "results"),
                "--permutation", str(permutation)]
        for field, value, expected_field in (
            ("retrieval", ["changed document", "document 2"], "candidate"),
            ("question", "changed question", "question"),
            ("answer", "changed answer", "answer"),
        ):
            with self.subTest(field=field):
                data_file.write_text(json.dumps([dict(original, **{field: value})]))
                with patch.object(sys, "argv", args), patch.object(sampling, "launch_command") as launch:
                    with self.assertRaisesRegex(ValueError, f"{expected_field} changed for query_id='q1'"):
                        sampling.offpolicy()
                    launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
