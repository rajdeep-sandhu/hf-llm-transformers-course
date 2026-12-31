"""Chapter 1, Section 9: Bias and Limitations."""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full", app_title="Bias and Limitations")

with app.setup:
    import marimo as mo
    from transformers import pipeline


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Bias and Limitations
    """)


@app.cell
def _():
    unmasker = pipeline(task="fill-mask", model="bert-base-uncased")


if __name__ == "__main__":
    app.run()
