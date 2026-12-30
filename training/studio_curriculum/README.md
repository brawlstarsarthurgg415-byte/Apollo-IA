# Apollo Studio first-party curriculum v1

This is a small AI-assisted, first-party teaching curriculum drafted specifically for the Apollo Studio programming, visual-SVG and storyboard agents in response to the maintainer's request. It contains no copied third-party source, remote assets or personal data. It is not claimed to be independently human-authored or line-by-line human-reviewed. The manifests deliberately set `human_reviewed=false` and preserve this distinction.

The curriculum is licensed under the adjacent MIT License selected for these original Apollo project examples. The preparation pipeline verifies the exact MIT license file hash and every source-file hash, pins the source to the checked-out Git commit, validates the license grant text and validates the files through the existing dataset/privacy pipeline. This is a provenance and content-integrity check, not independent legal advice or a human review of authorship.

The `train/` directory teaches small independent skills: minimal WebGL scenes, frame-based motion/physics, SVG composition and short storyboard JSON. It deliberately contains no complete Flappy Bird game, final Flappy Bird cover or final Flappy Bird ad. The `validation/` directory contains different project examples and is kept outside the training fingerprint. The Flappy Bird task in `training/evaluation/studio_tasks.jsonl` is held out from both training and validation.

The manifests use `origin_type=project_authored`, record a pinned Git commit and exact source/license hashes, and set `privacy_scan_status=passed`. That privacy scan is heuristic; it does not replace independent human review. The usual external-source workflow remains unchanged and still requires explicit human review, verified license/terms/robots/privacy checks and manual promotion.

No full game, cover layout or ad storyboard is supplied as a reusable template. Model-generated content must be inspected in the Studio trace. The SVG allowlist and HTML syntax scan are format checks only, not a sandbox.
