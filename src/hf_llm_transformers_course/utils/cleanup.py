"""Utilities for cache and general cleanup."""

import marimo as mo
from huggingface_hub import CachedRepoInfo, scan_cache_dir


class Cleanup:
    """Utilities for cache and general cleanup."""

    @staticmethod
    def clear_hf_cache() -> tuple[list[dict[str, str]], str]:
        """Clear the local Hugging Face cache of models."""
        hf_cache_info = scan_cache_dir()

        model_repos: list[CachedRepoInfo] = [
            repo
            for repo in sorted(
                hf_cache_info.repos, key=lambda repo: repo.size_on_disk, reverse=True
            )
            if repo.repo_type == "model"
        ]

        repos: list[dict[str, str]] = [
            {
                "repo_id": repo.repo_id,
                "repo_size": repo.size_on_disk_str,
            }
            for repo in model_repos
        ]

        # pyrefly: ignore[bad-assignment]
        revisions: list[str] = [
            # pyrefly: ignore[not-a-type]
            *(revision.commit_hash for revision in repo.revisions)
            for repo in model_repos
        ]

        delete_strategy = hf_cache_info.delete_revisions(*revisions)
        expected_freed_size: str = delete_strategy.expected_freed_size_str

        delete_strategy.execute()

        return repos, expected_freed_size

    @staticmethod
    def hf_cache_clear_reminder() -> mo.callout:
        """Return a reminder to clear the Hugging Face cache."""
        cache_reminder = mo.md(
            "Before finishing the notebook, press "
            "**Clear Hugging Face Cache** to release storage "
            "occupied by downloaded models."
        )

        return mo.callout(
            value=cache_reminder,
            title="Notebook reminder!",
            kind="info",
        )

    @staticmethod
    def get_clear_cache_button() -> mo.ui.run_button:
        """Return a run button with a 'clear cache' label."""
        return mo.ui.run_button(
            label="Clear Hugging Face Cache",
            kind="success",
            tooltip="Clear all downloaded models from the Hugging Face cache.",
        )
