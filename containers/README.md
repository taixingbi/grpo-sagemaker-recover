# Containers

No custom image is built. The job uses an AWS Hugging Face Deep Learning Container, pinned by digest in `configs/baseline.json`.

The package versions there were read from the image's own build history in ECR. The training script logs the versions it finds at start.

Build a custom image only if a needed package is missing. Phase 1 runs with network isolation, so packages cannot be installed at start-up.
