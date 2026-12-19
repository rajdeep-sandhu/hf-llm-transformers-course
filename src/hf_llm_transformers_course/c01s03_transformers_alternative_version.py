"""Chapter 1, Section 3: Transformers, What Can They Do? (Alternative Version)."""

# /// script
# dependencies = [
#     "huggingface-hub==2.5.0",
#     "marimo",
#     "torch==2.15.0",
#     "torchvision==0.29.2",
#     "transformers[torch, sentencepiece]==5.24.0",
# ]
# requires-python = ">=3.15"
# ///

# ruff: noqa: E501

import marimo

__generated_with = "0.26.0"
app = marimo.App(
    width="full",
    app_title="Transformers, What Can They Do? (Alternative Version)",
)

with app.setup:
    from typing import Any

    import marimo as mo
    import torch
    from huggingface_hub import scan_cache_dir
    from transformers import (
        AutoModelForQuestionAnswering,
        AutoTokenizer,
        pipeline,
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Transformers, what can they do?
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    - Run this notebook in sandbox mode. From project root:

        ```bash
        marimo edit --sandbox --watch "src/hf_llm_transformers_course/c01s03_transformers_alternative_version.py"
        ```

    - The notebook uses `transformers > v5.24.0`, which does not support some of the pipelines in the original course, which likely uses a `4.x` version. The course notebooks do not pin these dependencies.
    - The notebook contains examples in addition to those from the course.
    - Results are cached to disk where possible for expensive computations.
    - The first run will, however, take longer due to model downloads and initial computation.
    """)


@app.cell(hide_code=True)
def _():
    cache_reminder = mo.md(
        "Before finishing the notebook, press "
        "**Clear Hugging Face Cache** to release storage "
        "occupied by downloaded models."
    )
    mo.callout(
        value=cache_reminder,
        title="Notebook reminder!",
        kind="info",
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Sentiment Analysis

    Assigns a sentiment and confidence score to the text.
    """)


@app.function
@mo.persistent_cache
def classify_sentiment(text: str | list[str]):
    """Classify sentiment for provided text.

    Args:
        text (str | list[str]): Text to classsify
    """
    # pyrefly: ignore[no-matching-overload]
    sentiment_classifier = pipeline("sentiment-analysis")

    result = sentiment_classifier(text)

    return result


@app.cell
def _():
    classify_sentiment(
        text="I've been waiting for a HuggingFace course my whole life."
    )


@app.cell
def _():
    classify_sentiment(
        text=[
            "I've been waiting for a HuggingFace course my whole life.",
            "I hate this so much!",
        ]
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Zero Shot Classification

    Accepts labels to which to assign the text. Returns the labels with a confidence score corresponding to each.
    """)


@app.cell
def _():
    zero_shot_classifier = pipeline("zero-shot-classification")

    with mo.persistent_cache(name="zero_shot_classifier"):
        zero_shot_classification: dict[str, object] = zero_shot_classifier(
            "This is a course about the Transformers library.",
            candidate_labels=["education", "politics", "business"],
        )
    return (zero_shot_classification,)


@app.cell
def _(zero_shot_classification: dict[str, object]):
    zero_shot_classification


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Text Generation

    Autocompletes a given prompt.

    - The output is not cached, as this is meant to demonstrate different text generated on each run.
    """)


@app.cell
def _():
    text_generator = pipeline(task="text-generation", model="distilgpt2")

    generated_text: list[dict[str, str]] = text_generator(
        "In this course, we will teach you how to",
        max_length=30,
        num_return_sequences=2,
    )
    return (generated_text,)


@app.cell
def _(generated_text: list[dict[str, str]]):
    generated_text


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Fill Mask

    Predicts missing words in a sentence.
    """)


@app.cell
def _():
    unmasker = pipeline(task="fill-mask")

    with mo.persistent_cache(name="unmasker"):
        fill_predictions: list[dict[str, object]] = unmasker(
            "This course will teach you all about <mask> models.", top_k=2
        )
    return (fill_predictions,)


@app.cell
def _(fill_predictions: list[dict[str, object]]):
    fill_predictions


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Named Entity Recognition

    Identifies entities like persons, organisations or locations in a sentence.
    """)


@app.cell
def _():
    # pyrefly: ignore[no-matching-overload]
    entity_recognizer = pipeline(task="ner", aggregation_strategy="simple")

    with mo.persistent_cache(name="ner"):
        named_entities: list[dict[str, object]] = entity_recognizer(
            "My name is Mickey Mouse and I work at Disney World in Florida."
        )
    return entity_recognizer, named_entities


@app.cell
def _(entity_recognizer):
    entity_recognizer


@app.cell
def _(named_entities: list[dict[str, object]]):
    named_entities


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Extractive Question Answering

    Extracts answers to a question from a given context.

    - **Text generation** is used with an instruction-tuned chat model, as the `"question-answering"` task has been removed in `transformers` v5.
    - Alternatively `AutoModelForQuestionAnswering` can be used.
    """)


@app.cell
def _():
    context: str = (
        "My name is Mickey Mouse and I work at Disney World in Florida."
    )
    question: str = "Where do I work?"
    return context, question


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Question Answering using Text Generation
    """)


@app.function
@mo.persistent_cache
def generative_question_answerer(
    question: str, context: str
) -> list[dict[str, str]]:
    """Answer a question using text generation.

    Args:
        context (str): Context from which to extract the answer
        question (str): The question asked
    """
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"

    text_generator = pipeline(task="text-generation", model=model_name)

    message: list[dict[str, str]] = [
        {
            "role": "user",
            "content": (
                "Answer the question using only the provided context.\n"
                f"Context: {context}\n"
                f"Question: {question}"
            ),
        }
    ]

    answer: list[dict[str, Any]] = text_generator(message)

    return answer


@app.cell
def _(context: str, question: str):
    generative_question_answerer(question=question, context=context)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Question Answering using `AutoModelForQuestionAnswering`

    **Limitations**

    - The score may differ from the original `"question-answering"` pipeline due to differences in special-token handling.
    - This does not implement batching, sliding context windows or unanswerable question handling.
    - The confidence score represents the model's estimated probability for the answer span, not a calibrated probability that the answer is correct.
    """)


@app.function
@mo.persistent_cache
def automodel_question_answerer(
    question: str, context: str, max_answer_length: int
) -> dict[str, object]:
    """Answer a question using AutoModelForQuestionAnswering.

    Args:
        context (str): Context from which to extract the answer
        question (str): The question asked
        max_answer_length (int): Maximum length for answer
    """
    model_name: str = "distilbert/distilbert-base-cased-distilled-squad"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)

    inputs = tokenizer(
        question, context, return_tensors="pt", return_offsets_mapping=True
    )

    offsets = inputs.pop("offset_mapping")[0]

    context_mask = torch.tensor(
        [seq_id == 1 for seq_id in inputs.sequence_ids()]
    )

    with torch.inference_mode():
        outputs = model(**inputs)

    # exclude question and special tokens
    start_logits = outputs.start_logits[0].masked_fill(
        ~context_mask, -torch.inf
    )
    end_logits = outputs.end_logits[0].masked_fill(
        ~context_mask, -torch.inf
    )

    # convert logits to probabilities
    start_probs = torch.softmax(start_logits, dim=0)
    end_probs = torch.softmax(end_logits, dim=0)

    # calculate scores for possible answer spans
    scores = torch.outer(start_probs, end_probs)

    # exclude invalid and excessively long spans
    scores = scores.triu().tril(max_answer_length - 1)

    # select the highest scoring span
    start_token, end_token = divmod(
        scores.argmax().item(), scores.shape[1]
    )

    start = offsets[start_token][0].item()
    end = offsets[end_token][1].item()

    return {
        "score": scores[start_token, end_token].item(),
        "start": start,
        "end": end,
        "answer": context[start:end],
    }


@app.cell
def _(context: str, question: str):
    automodel_question_answerer(
        question=question, context=context, max_answer_length=15
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Summarization

    Summarizes long text.

    - **Text generation** is used with an instruction-tuned chat model, as the `"summarization"` task has been removed in `transformers` v5.
    """)


@app.cell
def _():
    long_text: str = """
        America has changed dramatically during recent years. Not only has the number of 
        graduates in traditional engineering disciplines such as mechanical, civil, 
        electrical, chemical, and aeronautical engineering declined, but in most of 
        the premier American universities engineering curricula now concentrate on 
        and encourage largely the study of engineering science. As a result, there 
        are declining offerings in engineering subjects dealing with infrastructure, 
        the environment, and related issues, and greater concentration on high 
        technology subjects, largely supporting increasingly complex scientific 
        developments. While the latter is important, it should not be at the expense 
        of more traditional engineering.

        Rapidly developing economies such as China and India, as well as other 
        industrial countries in Europe and Asia, continue to encourage and advance 
        the teaching of engineering. Both China and India, respectively, graduate 
        six and eight times as many traditional engineers as does the United States. 
        Other industrial countries at minimum maintain their output, while America 
        suffers an increasingly serious decline in the number of engineering graduates 
        and a lack of well-educated engineers.
    """
    return (long_text,)


@app.function
@mo.persistent_cache
def generative_summarizer(
    context: str, max_new_tokens: int = 256
) -> list[dict[str, str]]:
    """Summarize text using text generation.

    Args:
        context (str): Text to summarize.
        max_new_tokens (int): Maximum number of tokens to generate.
    """
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"

    text_generator = pipeline(task="text-generation", model=model_name)

    message: list[dict[str, str]] = [
        {
            "role": "user",
            "content": (
                "Summarize the text in the provided context.\n"
                f"Context: {context}"
            ),
        }
    ]

    summary: list[dict[str, Any]] = text_generator(
        message,
        do_sample=False,
        return_full_text=False,
        max_new_tokens=max_new_tokens,
    )

    return summary


@app.cell
def _(long_text: str):
    generative_summarizer(context=long_text)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Translation

    Translates text from one language into another.

    - **Text generation** is used with an instruction-tuned chat model, as the `"translation"` task has been removed in `transformers` v5.
    """)


@app.cell
def _():
    text_to_translate: str = "Ce cours est produit par Hugging Face."
    target_language: str = "English"
    return target_language, text_to_translate


@app.function
@mo.persistent_cache
def generative_translator(
    context: str, target_language: str, max_new_tokens: int = 512
) -> list[dict[str, str]]:
    """Translate text using text generation.

    Args:
        context (str): Text to translate.
        target_language (str): Language to tranlate into. Should be supported by the model.
        max_new_tokens (int): Maximum number of tokens to generate.
    """
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"

    text_generator = pipeline(task="text-generation", model=model_name)

    message: list[dict[str, str]] = [
        {
            "role": "user",
            "content": (
                "Translate the text in the provided context into the target language.\n"
                f"Context: {context}\n"
                f"Target Language: {target_language}"
            ),
        }
    ]

    translation: list[dict[str, Any]] = text_generator(
        message,
        do_sample=False,
        return_full_text=False,
        max_new_tokens=max_new_tokens,
    )

    return translation


@app.cell
def _(target_language: str, text_to_translate: str):
    generative_translator(
        context=text_to_translate, target_language=target_language
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Image Classification

    Identifies objects in an image.
    """)


@app.cell
def _():
    image_url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/pipeline-cat-chonk.jpeg"
    return (image_url,)


@app.function
@mo.persistent_cache
def classify_image(image_url: str):
    """Classify the provided image.

    Args:
        image_url: url of the image.
    """
    image_classifier = pipeline(
        task="image-classification", model="google/vit-base-patch16-224"
    )

    return image_classifier(image_url)


@app.cell
def _(image_url):
    mo.vstack(
        [
            mo.image(
                src=image_url,
                width=500,
                alt="Image for classification",
                rounded=True,
            ),
            classify_image(image_url=image_url),
        ]
    )


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Automatic Speech Recognition

    Convert speech to text.

    The following applies to running the notebook on a CPU 2-core, 8GB RAM, 32GB GitHub Codespace (without `persistent_cache`). Results may differ on other platforms.

    - `openai/whisper-large-v3` is recommended by the course, but takes around 18m 35s on a 2-core Codespace, or crashes the Marimo kernel.
    - `openai/whisper-medium` crashes the Marimo kernel.
    - `openai/whisper-small` 41.5s with correct inference.
    - `openai/whisper-base` 12s with correct inference.
    - `openai/whisper-tiny` takes 14s, with a tradeoff in accuracy.

    `openai/whisper-base` is therefore used.
    """)


@app.cell
def _():
    audio_url: str = "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac"
    return (audio_url,)


@app.function
@mo.persistent_cache
def transcribe_audio(audio_url: str):
    """Transcribe the provided audio.

    Args:
        audio_url: url of the audio.
    """
    audio_transcriber = pipeline(
        task="automatic-speech-recognition", model="openai/whisper-base"
    )

    return audio_transcriber(audio_url)


@app.cell
def _(audio_url: str):
    mo.vstack([mo.audio(src=audio_url), transcribe_audio(audio_url=audio_url)])


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Clear The Hugging Face Cache

    Reclaiming space is important to keep the cache manageable.
    """)


@app.function
def clear_hf_cache() -> tuple[list[dict[str, Any]], str]:
    """Clear the local Hugging Face cache of models."""
    hf_cache_info = scan_cache_dir()

    repos: list[dict[str, Any]] = [
        {
            "repo_id": repo_info.repo_id,
            "repo_size": repo_info.size_on_disk_str,
        }
        for repo_info in sorted(
            hf_cache_info.repos,
            key=lambda repo: repo.size_on_disk,
            reverse=True,
        )
    ]

    # pyrefly: ignore[bad-assignment]
    revisions: list[str] = [
        # pyrefly: ignore[not-a-type]
        *(revision.commit_hash for revision in repo.revisions)
        for repo in hf_cache_info.repos
        if repo.repo_type == "model"
    ]

    delete_strategy = hf_cache_info.delete_revisions(*revisions)
    expected_freed_size: str = delete_strategy.expected_freed_size_str

    delete_strategy.execute()

    return repos, expected_freed_size


@app.cell(hide_code=True)
def _():
    clear_cache_button = mo.ui.run_button(
        label="Clear Hugging Face Cache",
        kind="success",
        tooltip="Clear all downloaded models from the Hugging Face cache.",
    )

    clear_cache_button
    return (clear_cache_button,)


@app.cell
def _(clear_cache_button):
    # Clear the cache only if the button is pressed
    if clear_cache_button.value:
        cache_cleared_result = clear_hf_cache()
        mo.output.append(
            mo.vstack(
                [
                    mo.md("Cleared the following model repositories:"),
                    cache_cleared_result,
                ]
            )
        )


if __name__ == "__main__":
    app.run()
