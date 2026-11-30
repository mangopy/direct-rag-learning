"""Exercise the documented weight command in a fresh Python process."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.instruction import generation_instruction


class EntrypointTests(unittest.TestCase):
    def test_weight_cli_from_outside_repository_without_pythonpath(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            candidates = ["Document A", "Document B"]
            samples, rewards = [], []
            for sample_id, (order, loss) in enumerate([([1, 2], 9.0), ([2, 1], 0.1)]):
                samples.append({
                    "query_id": "q", "sample_id": sample_id, "question": "Question?",
                    "candidate": candidates, "text": " > ".join(f"[{i}]" for i in order),
                })
                rewards.append({
                    "query_id": "q", "sample_id": sample_id, "response": "Answer",
                    "prompt": generation_instruction("Question?", [candidates[i - 1] for i in order]),
                    "log_probs": loss,
                })
            (folder / "samples.json").write_text(json.dumps(samples))
            (folder / "rewards.json").write_text(json.dumps(rewards))
            env = dict(os.environ, PROCEDURE="weight", PYTHONDONTWRITEBYTECODE="1")
            env.pop("PYTHONPATH", None)
            result = subprocess.run(
                [sys.executable, str(ROOT / "src/run.py"),
                 "--permutation_file", str(folder / "samples.json"),
                 "--permutation_reward_file", str(folder / "rewards.json"),
                 "--output_folder", str(folder / "output"), "--top_k", "2"],
                cwd=folder, env=env, text=True, capture_output=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            outputs = list((folder / "output").glob("train.gen.*.json"))
            self.assertEqual(len(outputs), 1)
            rows = json.loads(outputs[0].read_text())
            self.assertEqual(len(rows), 2)
            self.assertLess(rows[0]["probs"], rows[1]["probs"])
            self.assertAlmostEqual(sum(row["probs"] for row in rows), 1.0)


if __name__ == "__main__":
    unittest.main()
