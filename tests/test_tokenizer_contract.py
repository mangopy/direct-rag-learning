"""Optional real-tokenizer checks; no model weights or GPU are needed."""
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utilize.generation import chat_prompts


@unittest.skipUnless(os.environ.get("DRO_TEST_REAL_TOKENIZERS") == "1", "requires cached Qwen and Mistral tokenizers")
class TokenizerContractTests(unittest.TestCase):
    def test_inference_ids_are_the_chat_training_prefix(self):
        from transformers import AutoTokenizer

        for name in ("Qwen/Qwen2.5-7B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3"):
            with self.subTest(model=name):
                tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
                prompt = "Question: What is the capital of France?\nYour answer: "
                inputs = chat_prompts(tokenizer, [prompt])
                ids = inputs[0]["prompt_token_ids"]
                training_ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}, {"role": "assistant", "content": "Paris"}],
                    tokenize=True, add_generation_prompt=False, return_dict=False,
                )
                self.assertIsInstance(ids, list)
                self.assertTrue(all(isinstance(token, int) for token in ids))
                self.assertEqual(training_ids[:len(ids)], ids)
                self.assertNotEqual(ids, tokenizer.encode(prompt))


if __name__ == "__main__":
    unittest.main()
