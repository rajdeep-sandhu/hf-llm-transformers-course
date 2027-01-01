"""Utilities for cache and general cleanup."""
from typing import Any

from huggingface_hub import scan_cache_dir


class Cleanup:
    """Utilities for cache and general cleanup."""

    @staticmethod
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
