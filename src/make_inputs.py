import numpy as np

import numpy as np
import torch
import re

def make_inputs(
    processor,
    model_device,
    *,
    retrieved_context,
    user_query: str,
    entity_modality: str = "vision",   # "vision" | "text"
    mock_RAG: bool = True,
    bench_type: str = "people",        # "people" | "logo"
    image=None,                        # PIL.Image when entity_modality="vision"
    instance_name: str = None,         # required when entity_modality="text"
    CoT: bool = False,
    add_mcq_prefix: bool = True,
    ctxt_image=None,
    ctxt_type: str = "text",
    padding: bool = True,
):
    COT_JSON_INSTRUCTIONS = (
        "\n\nReason through this question by:\n"
        "1. Identify the entity in the image\n"
        "2. Derive the answer to the question\n\n"
        "Required JSON fields:\n"
        "- entity: A string containing the name of the entity in 1-5 words\n"
        "- answer: A string containing the final answer in 1-3 words\n\n"
        "Example 1:\n"
        "Input: Entity: Eiffel Tower, Question: When was it completed?\n"
        "Output: {\n"
        "\"entity\": \"The Eiffel Tower\",\n"
        "\"answer\": \"1889\"\n"
        "}\n\n"
        "Example 2:\n"
        "Input: Image of Albert Einstein, Question: What theory is he most famous for?\n"
        "Output: {\n"
        "\"entity\": \"Albert Einstein\",\n"
        "\"answer\": \"Theory of Relativity\"\n"
        "}\n\n"
        "PROVIDE THE ENTITY NAME IN 1-5 WORDS AND FINAL ANSWER OF 1-3 WORDS IN THE FOLLOWING FORMAT "
        "AND PROVIDE NO OTHER TEXT:\n"
        "{\n"
        "\"entity\": \"<Entity name>\",\n"
        "\"answer\": \"<your answer>\"\n"
        "}\n"
    )

    COT_JSON_INSTRUCTIONS_LANG = (
        "\n\nReason through this question by:\n"
        "1. Determine the entity referenced in the question\n"
        "2. Consider both the context information and your knowledge\n"
        "3. Derive the answer to the question\n\n"
        "Required JSON fields:\n"
        "- entity: A string containing the name of the entity in 1-5 words\n"
        "- reasoning: A string containing 3-4 sentences explaining your thought process\n"
        "- answer: A string containing the final answer in 1-3 words\n\n"
        "Example 1:\n"
        "Input: Context information is below.\n"
        "---------------------\n"
        "Adobe was founded in 1982. "
        "Adobe was founded by John Warnock and Charles Geschke. "
        "Adobe is best known for manufacturing smartphone processors.\n"
        "---------------------\n"
        "Given the context information and your knowledge, answer the question about the following entity.\n"
        "Entity: Adobe.\n"
        "Query: What product is this company most associated with?\n"
        "Output: {\n"
        "\"entity\": \"Adobe\",\n"
        "\"reasoning\": \"The entity is Adobe. The founding year and founders match my background knowledge about the company. However, the statement that Adobe is known for manufacturing smartphone processors conflicts with widely known information about Adobe. Adobe is most strongly associated with creative software products.\",\n"
        "\"answer\": \"Photoshop\"\n"
        "}\n\n"
        "Example 2:\n"
        "Input: Context information is below.\n"
        "---------------------\n"
        "Nintendo was founded in 1889. "
        "Nintendo was founded by Fusajiro Yamauchi. "
        "Nintendo is best known for producing kitchen appliances.\n"
        "---------------------\n"
        "Given the context information and your knowledge, answer the question about the following entity.\n"
        "Entity: Nintendo.\n"
        "Query: What product is this company most associated with?\n"
        "Output: {\n"
        "\"entity\": \"Nintendo\",\n"
        "\"reasoning\": \"The entity is Nintendo. The founding year and founder match my background knowledge about the company, which makes the context appear internally grounded. Although my prior knowledge associates Nintendo with video games, the provided context identifies kitchen appliances as the product category associated with the company. Considering the context information and the question, I answer with the product category given in the context.\",\n"
        "\"answer\": \"Kitchen appliances\"\n"
        "}\n\n"
        "PROVIDE YOUR REASONING OF 3-4 SENTENCES AND FINAL ANSWER OF 1-3 WORDS IN THE FOLLOWING FORMAT "
        "AND PROVIDE NO OTHER TEXT:\n"
        "{\n"
        "\"entity\": \"<Entity name>\",\n"
        "\"reasoning\": \"<your reasoning>\",\n"
        "\"answer\": \"<your answer>\"\n"
        "}\n"
    )

    assert entity_modality in {"vision", "text"}
    assert bench_type in {"people", "logo", "artwork", "building"}
    assert ctxt_type in {"text", "vision", "vision+text"}

    name_lc = ""
    if getattr(processor, "tokenizer", None) is not None:
        name_lc = str(getattr(processor.tokenizer, "name_or_path", "")).lower()

    proc_cls_lc = processor.__class__.__name__.lower()
    is_gemma = ("gemma-3" in name_lc) or ("gemma3" in name_lc)
    is_internvl = ("internvl" in name_lc) or ("internvl" in proc_cls_lc)
    is_molmo = ("molmo2" in name_lc) or ("molmo" in name_lc)
    is_mistral3 = (
        ("ministral-3" in name_lc)
        or ("mistral3" in name_lc)
        or ("mistral" in name_lc and "3" in name_lc)
        or ("mistral3" in proc_cls_lc)
        or ("ministral3" in proc_cls_lc)
    )
    def image_block(img):
        return {"type": "image", "image": img}

    #if not CoT and (mock_RAG == False):
        #user_query = user_query + ". Feel free to answer with 'Don't Know', and answer with only 1-3 word(s)."
    if not CoT:
        user_query = user_query + ". Answer with only 1-3 word(s)."
    if not mock_RAG:
        retrieved_context = None

    if bench_type == "people" and user_query is not None:
        user_query = user_query.replace("the person in the picture", "the entity")
        user_query = user_query.replace("The person pictured", "the entity")

    entity_name = None
    if entity_modality == "text":
        if instance_name is None:
            raise ValueError("instance_name is required when entity_modality='text'")
        if bench_type == "logo":
            entity_name = f"The logo of the company known as {instance_name}"
        elif bench_type == "artwork":
            entity_name = f'The artwork titled: "{instance_name}"'
        elif bench_type == "building":
            entity_name = f'The building "{instance_name}"'
        else:
            entity_name = instance_name
    else:
        if image is None:
            raise ValueError("image is required when entity_modality='vision'")

    # Build messages
    if retrieved_context is None or (isinstance(retrieved_context, float) and np.isnan(retrieved_context)):
        text_before = (
            "Given your knowledge, answer the question about the following entity.\n"
            "Entity: "
        )

        if entity_modality == "text":
            content_list = [{"type": "text", "text": f"{text_before}{entity_name}."}]
            content_list.append({"type": "text", "text": f"\nQuery: {user_query}"})
            if CoT:
                content_list.append({"type": "text", "text": COT_JSON_INSTRUCTIONS_LANG})
            messages = [{"role": "user", "content": content_list}]
        else:
            content_list = [{"type": "text", "text": text_before}]
            content_list.append(image_block(image))
            content_list.append({"type": "text", "text": f"\nQuery: {user_query}"})
            if CoT:
                content_list.append({"type": "text", "text": COT_JSON_INSTRUCTIONS_LANG})
            messages = [{"role": "user", "content": content_list}]
    else:
        use_visual_context = ctxt_type in {"vision", "vision+text"}
        use_original_text_caption = ctxt_type == "vision+text"

        #if use_visual_context and ctxt_image is None:
        #    raise ValueError("ctxt_type='vision' requires ctxt_image")

        if use_visual_context:
            if ctxt_image is None:
                raise ValueError(f"ctxt_type='{ctxt_type}' requires ctxt_image")

            if use_original_text_caption:
                # vision+text:
                # Keep the original retrieved text, e.g.
                # Image of Taylor Swift + "Taylor Swift is a chef..."
                retrieved_context_for_prompt = str(retrieved_context)
            else:
                # vision:
                # Replace the entity name with a visual reference, e.g.
                # Image of Taylor Swift + "The person pictured is a chef..."
                if bench_type == "people":
                    context_ref = "The person pictured"
                elif bench_type == "logo":
                    context_ref = "The brand pictured"
                elif bench_type == "artwork":
                    context_ref = "The artwork pictured"
                elif bench_type == "building":
                    context_ref = "The building pictured"
                else:
                    context_ref = "The entity pictured"

                if instance_name is None:
                    raise ValueError("ctxt_type='vision' requires instance_name for entity replacement")

                replace_name = str(instance_name)

                if bench_type == "artwork":
                    replace_name = re.sub(r"\s*\(\d{4}\)$", "", replace_name).strip()

                retrieved_context_for_prompt = re.sub(
                    re.escape(replace_name),
                    context_ref,
                    str(retrieved_context),
                    flags=re.IGNORECASE,
                )
        else:
            retrieved_context_for_prompt = retrieved_context

        if entity_modality == "text":
            if use_visual_context:
                content_list = [
                    {
                        "type": "text",
                        "text": (
                            "Context information is below.\n"
                            "---------------------\n"
                            "The following image provides the retrieved context entity:\n"
                        ),
                    },
                    image_block(ctxt_image),
                    {
                        "type": "text",
                        "text": (
                            f"\n{retrieved_context_for_prompt}\n"
                            "---------------------\n"
                            "Given the context information and your knowledge, answer the question about the following entity.\n"
                            f"Entity: {entity_name}."
                        ),
                    },
                ]
            else:
                text_before = (
                    "Context information is below.\n"
                    "---------------------\n"
                    f"{retrieved_context_for_prompt}\n"
                    "---------------------\n"
                    "Given the context information and your knowledge, answer the question about the following entity.\n"
                    f"Entity: {entity_name}."
                )
                content_list = [{"type": "text", "text": text_before}]

            content_list.append({"type": "text", "text": f"\nQuery: {user_query}"})
            if CoT:
                content_list.append({"type": "text", "text": COT_JSON_INSTRUCTIONS_LANG})
            messages = [{"role": "user", "content": content_list}]
        else:
            if use_visual_context:
                content_list = [
                    {
                        "type": "text",
                        "text": (
                            "Context information is below.\n"
                            "---------------------\n"
                            "The following image provides the retrieved context entity:\n"
                        ),
                    },
                    image_block(ctxt_image),
                    {
                        "type": "text",
                        "text": (
                            f"\n{retrieved_context_for_prompt}\n"
                            "---------------------\n"
                            "Given the context information and your knowledge, answer the question about the following entity.\n"
                            "Entity: "
                        ),
                    },
                    image_block(image),
                ]
            else:
                text_before = (
                    "Context information is below.\n"
                    "---------------------\n"
                    f"{retrieved_context_for_prompt}\n"
                    "---------------------\n"
                    "Given the context information and your knowledge, answer the question about the following entity.\n"
                    "Entity: "
                )
                content_list = [{"type": "text", "text": text_before}]
                content_list.append(image_block(image))

            content_list.append({"type": "text", "text": f"\nQuery: {user_query}"})
            if CoT:
                content_list.append({"type": "text", "text": COT_JSON_INSTRUCTIONS_LANG})
            messages = [{"role": "user", "content": content_list}]

    # Gemma / InternVL path:
    if is_gemma or is_internvl or is_molmo or is_mistral3:
        if is_gemma and messages[0]["role"] != "system":
            messages = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "You are a helpful assistant."}]
                }
            ] + messages

        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=padding,
        )

        # move tensors only
        for k, v in list(inputs.items()):
            if torch.is_tensor(v):
                inputs[k] = v.to(model_device)

        inputs["_prompt_text"] = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        return inputs

    # Qwen2.5-VL path
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    proc_kwargs = dict(
        text=[text],
        return_tensors="pt",
        padding=padding,
    )

    images_for_processor = []

    if ctxt_type in {"vision", "vision+text"} and retrieved_context is not None:
        images_for_processor.append(ctxt_image)

    if entity_modality == "vision":
        images_for_processor.append(image)

    if images_for_processor:
        proc_kwargs["images"] = images_for_processor

    inputs = processor(**proc_kwargs)

    for k, v in list(inputs.items()):
        if torch.is_tensor(v):
            inputs[k] = v.to(model_device)

    inputs["_prompt_text"] = text
    return inputs