# Training workload design

A deliberately small supervised fine-tuning (SFT) job. It exists to exercise the platform, not to produce a good model.

## Selection

| Item | Choice | Reason |
|---|---|---|
| Model | [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), 135M parameters, Apache-2.0 | Smallest of the four open models compared (next: Qwen2.5-0.5B at 494M). Small checkpoints make recovery tests cheap |
| Dataset | [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k), CC BY-SA 3.0 | Human-written, 13 MB, one file, clear license. no_robots is non-commercial; the Capybara copy states no license |
| Instance | ml.g4dn.xlarge: one NVIDIA T4, 16 GB, 4 vCPU | $0.736 per hour, about half of ml.g5.xlarge. Quota available |
| Image | AWS Hugging Face container, PyTorch 2.8.0, CUDA 12.9 | Includes TRL. The CUDA 13 image was avoided because SageMaker's GPU driver version is not documented |
| Precision | fp16, weights kept in float32 | The T4 has no native bf16 |

Full revisions, hashes and the image digest are in `configs/baseline.json`.

| Package | Version |
|---|---|
| torch | 2.8.0 |
| transformers | 4.56.2 |
| trl | 0.23.0 |
| datasets | 4.1.0 |
| accelerate | 1.10.1 |

## Data preparation

Exact duplicates and empty responses are removed, then 2,000 training and 100 evaluation examples are drawn with a fixed seed. Loss is computed on the response only.

Examples whose prompt fills the 512-token limit are dropped, leaving 1,936 and 92. They have nothing to learn from, and **a batch made only of them produces a NaN loss.** Local tests exposed this before any paid run.

## Training settings

200 steps, batch size 8, 512 tokens at most, learning rate 5e-5 with 10 warm-up steps, a checkpoint every 50 steps, the newest two kept, seed 42. This is less than one pass over the data (1,600 of 1,936 examples).

## Memory

| | Value |
|---|---|
| Peak memory allocated by PyTorch (measured) | 8.5 GB of 16 GB |
| `GPUMemoryUtilization` in CloudWatch (measured) | 92% |

CloudWatch is higher because it includes memory PyTorch reserves but is not using. **An agent must not read 92% as "nearly out of memory".**

## Limits

- One seed and one configuration. The loss values show that training works, not how good the model is.
- Evaluation uses 92 examples.
- Mixed-precision GPU results need not repeat exactly.
