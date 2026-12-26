def format_chat_message(system_prompt, user_message):
    """Build a text-generation pipeline's chat input from a system prompt and a
    user message: a later step reads the two-message list as
    previous_result:<step>.text_inputs."""
    return {
        "text_inputs": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": user_message,
            },
        ]
    }


def batch_decode_post_process(processor, task, generated_ids):
    """Decode `generated_ids` with the processor of the pipeline the step's
    `pipeline_reference` names, and return the post-processed answer for the
    task tag `task`."""
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]

    parsed_answer = processor.post_process_generation(generated_text, task=task)

    return parsed_answer[task]


def get_dict_value(dict, key):
    """The value of `key` in the object `dict`, or null when it has no such key."""
    if key in dict:
        return dict[key]
    return None
