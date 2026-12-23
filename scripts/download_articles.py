"""
Download the public reading-list articles into the ignored local articles folder.
"""

import sys

from urllib.request import urlretrieve

from repository_paths import LOCAL_ARTICLES_DIR


# Keep these PDFs local because their licenses restrict redistribution. See docs/PRIVACY.md.
ARTICLES = {
    "Latent Diffusion Models.pdf": "https://arxiv.org/pdf/2112.10752",
    "ControlNet.pdf": "https://arxiv.org/pdf/2302.05543",
    "Latent Consistency Models.pdf": "https://arxiv.org/pdf/2310.04378",
    "LCM-LoRA.pdf": "https://arxiv.org/pdf/2311.05556",
}


def main() -> int:
    """
    Download the arXiv papers into the git-ignored docs/articles/local/ folder, skipping files already present.

    Returns:
        int: Process exit code, 0 when every paper is present.
    """
    LOCAL_ARTICLES_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0
    for name, url in ARTICLES.items():
        target = LOCAL_ARTICLES_DIR / name

        # Keep existing copies so reruns are quick and offline-safe.
        if target.exists():
            print(f"Present: {name}")
            continue

        # Download into a temporary file and rename once complete so a failed download never leaves a partial PDF behind.
        partial = target.with_suffix(".pdf.part")
        try:
            urlretrieve(url, partial)
            partial.replace(target)
            print(f"Downloaded: {name}")
        except OSError as error:
            partial.unlink(missing_ok=True)
            print(f"Failed: {name} ({error}). Check the network and rerun.", file=sys.stderr)
            failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
