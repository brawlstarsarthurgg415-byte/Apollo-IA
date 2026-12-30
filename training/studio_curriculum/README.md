# Apollo Studio first-party curriculum v1

This small curriculum was authored specifically for the Apollo Studio programming, visual-SVG and storyboard agents. It contains no copied third-party source, no pretrained weights, no remote assets and no personal data. The curriculum is licensed under the adjacent MIT License; the preparation pipeline verifies the license file hash and every source-file hash.

The train directory teaches small, independent skills: minimal WebGL scenes, frame-based motion/physics, SVG composition and short storyboard JSON. It deliberately contains no complete Flappy Bird game, final Flappy Bird cover or final Flappy Bird ad. The validation directory contains different project examples and is kept outside the training fingerprint. The eventual Flappy Bird 3D request is a held-out generation attempt, not a training example.

The manifests created by training/prepare_studio_curriculum.py label this as origin_type=project_authored, record the pinned Git commit and license hash, and set human_reviewed=false. The maintainer explicitly requested this first-party curriculum in the task on 2026-12-30; that scope approval is not represented as an independent human review of every line. The normal external-source path still requires explicit human review, license/terms/robots/privacy checks and manual promotion.

No full game, cover layout, or ad storyboard is provided as a reusable template. Model-generated content must be inspected in the Studio trace. The SVG allowlist and HTML syntax scan are format checks only, not a sandbox.
