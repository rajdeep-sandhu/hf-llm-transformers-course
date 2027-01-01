"""Chapter 1, Section 9: Bias and Limitations."""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="Bias and Limitations")

with app.setup:
    from typing import Any

    import marimo as mo
    from transformers import pipeline

    from hf_llm_transformers_course.utils import Cleanup


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Bias and Limitations
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    - From project root:

        ```bash
        marimo edit --watch "src/hf_llm_transformers_course/c01s09_bias_limitations.py"
        ```

    - The first run will take longer due to model downloads and initial computation.
    """)


@app.cell(hide_code=True)
def _():
    Cleanup.hf_cache_clear_reminder()


@app.cell
def _():
    unmasker = pipeline(task="fill-mask", model="bert-base-uncased")
    return (unmasker,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Fill mask example

    - BERT's fill-mask predictions have a gender bias, even though it is pre-trained on apparently neutral data.
    """)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Fill mask for male.
    """)


@app.cell
def _(unmasker):
    result_male: list[dict[str, Any]] = unmasker(inputs="This man works as a [MASK].")
    [r["token_str"] for r in result_male]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ### Fill mask for female.
    """)


@app.cell
def _(unmasker):
    result_female: list[dict[str, Any]] = unmasker(
        inputs="This woman works as a [MASK]."
    )
    [r["token_str"] for r in result_female]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Clear The Hugging Face Cache

    Reclaiming space is important to keep the cache manageable.
    """)


@app.cell(hide_code=True)
def _():
    clear_cache_button = Cleanup.get_clear_cache_button()
    clear_cache_button
    return (clear_cache_button,)


@app.cell
def _(clear_cache_button):
    # Clear the cache only if the button is pressed
    if clear_cache_button.value:
        cache_cleared_result = Cleanup.clear_hf_cache()
        mo.output.append(
            mo.vstack(
                [
                    mo.md("Cleared the following model repositories (estimated size):"),
                    cache_cleared_result,
                ]
            )
        )


if __name__ == "__main__":
    app.run()
