"""Chapter 2, Section 2: Behind The Pipeline."""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="Behind The Pipeline")

with app.setup:
    import marimo as mo
    from transformers import AutoTokenizer, BatchEncoding, pipeline


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Behind The Pipeline
    """)


@app.cell
def _():
    raw_inputs: list[str] = [
        "I've been waiting for a HuggingFace course my whole life.",
        "I hate this so much!",
    ]
    return (raw_inputs,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Sentiment Analysis using `pipeline()`
    """)


@app.cell
def _(raw_inputs: list[str]):
    # pyrefly: ignore[no-matching-overload]
    classifier = pipeline("sentiment-analysis")
    classifier(raw_inputs)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Sentiment Analysis without Using `pipeline()`

    - This is an approximation of the steps used by `pipeline()`, to accomplish the same task manually.
    """)


@app.cell
def _():
    checkpoint: str = "distilbert-base-uncased-finetuned-sst-2-english"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    return (tokenizer,)


@app.cell
def _(raw_inputs: list[str], tokenizer):
    inputs: BatchEncoding = tokenizer(
        raw_inputs, padding=True, truncation=True, return_tensors="pt"
    )
    inputs


if __name__ == "__main__":
    app.run()
