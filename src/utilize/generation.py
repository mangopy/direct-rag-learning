"""Use the model's chat format without tokenizing special tokens twice."""


def chat_prompts(tokenizer, prompts):
    return [
        {
            "prompt_token_ids": tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
            )
        }
        for prompt in prompts
    ]
