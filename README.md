# StreamDriveBench: One Event, Three Tests, One Blind Spot
StreamDriveBench is an event-centric benchmark for multimodal large language models (MLLMs) that understand driving video streams. It evaluates three complementary temporal abilities around the same driving context.

![StreamDriveBench overview](assets/teaser.png)

## Abstract
Reliable understanding of driving video streams requires MLLMs to interpret continuously evolving driving events, which is critical for safe driving assistance. Such understanding involves three complementary temporal perspectives: interpreting the past, recognizing the present, and anticipating the future. However, existing driving and streaming benchmarks largely evaluate these capabilities separately, leaving it unclear whether models can consistently understand, anticipate, and timely confirm the same event.
To address this gap, we introduce StreamDriveBench, an event-centric benchmark linking three complementary tasks through shared driving-event transitions. History QA grounds current states using past observations; Prediction QA anticipates short-term future outcomes; and Event QA requires responding when a specified event first becomes observable, while remaining silent beforehand or if it never occurs. StreamDriveBench comprises 1,935 human-verified QA pairs across 815 event groups and 14 driving-event categories, drawn from 648 videos spanning 100 hours. 
Our extensive evaluations reveal a substantial gap between current MLLMs and human experts in driving-event understanding. Despite achieving promising performance in historical understanding and future prediction, MLLMs exhibit a critical blind spot in timely event confirmation, revealing limited proactive responsiveness in streaming scenarios. These findings highlight the importance of StreamDriveBench in advancing the study of evidence-grounded understanding and proactive responses in driving video streams.


| Task | Question | Evaluation target |
| --- | --- | --- |
| **History QA** | What is happening now, given earlier observations? | Grounded understanding of the observed past |
| **Prediction QA** | What is likely to happen next? | Short-term anticipation from past and present frames |
| **Event QA** | When does a specified event first become observable? | Evidence-supported response timing and silence before the trigger |

The three task families are associated with driving events and temporally grounded evidence. They are evaluated independently, so a model can be measured on historical understanding, anticipation, and timely confirmation without assuming that all three answers must succeed in sequence.

## Benchmark Statistics

![Statistics](assets/benchmark_statistics.png)

- **1,935** human-verified QA pairs across the three task families
- **815** event groups, including **444** groups with all three task families
- **648** videos or video intervals spanning approximately **100 hours**
- **14** driving-event categories and **360K** evaluated frames
- 1 Hz visual observations with causal evaluation windows

This GitHub repository is a **code-only release**. It contains the open-source model evaluation code and protocol utilities. The QA annotations, labels, frame inventories, model outputs, and source videos are distributed separately under their applicable data terms.

## Repository layout

```text
StreamDriveBench/
├── assets/                 # README figures
├── experiments/            # Open-source model evaluation entry points
├── scripts/                # Open-source evaluation launchers and utilities
├── src/sdb_release/        # Release loading and protocol utilities
├── open_source_models/     # Source snapshots for the open streaming models
├── requirements.txt
└── README.md
```

The repository excludes QA data, evaluation outputs, local runtime wheels, credentials, caches, and closed-source API evaluation code. The source repository therefore remains suitable for a public clone.

## Installation

```bash
git clone https://github.com/HelloWorld416/StreamDriveBench.git
cd StreamDriveBench
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Evaluation scripts accept a local `--release` directory containing the separately distributed benchmark metadata and a local model checkpoint. The original driving videos and prepared frames remain governed by their source dataset terms and are not redistributed here.

## Validate the release

Run the open-source evaluation preflight after making the benchmark release and source media available locally.

```bash
python scripts/evaluate_vlms.py \
  --release /path/to/StreamDriveBench-release/data \
  --context /path/to/StreamDriveBench-release/evaluation/window15_1935_v1 \
  --model qwen3-vl-8b --preflight
```

The preflight checks release identity, causal windows, frame availability, model files, and the evaluation contract without loading model weights.

## Evaluation protocol

The default benchmark protocol uses 1 Hz observations and a 15-second causal context window. At a query time `t`, a model receives observations from `max(segment_start, t - 15)` through `t`. Future frames are excluded from the model input.

- **History QA** is answered at the query time using the permitted past observations.
- **Prediction QA** is judged against a recorded short-term outcome.
- **Event QA** monitors until the question-specific endpoint. Positive cases should respond when the event first becomes observable. Negative cases should remain silent and use `SILENT` as the answer value.

The pinned input snapshot is part of the separately distributed benchmark release. The code-only repository does not include that snapshot.

For a single local model, use the existing launcher and select a supported model through `MODELS`.

```bash
MODELS=qwen3-vl-8b \
  RELEASE_ROOT=/path/to/StreamDriveBench-release/data \
  EVAL_CONTEXT=/path/to/StreamDriveBench-release/evaluation/window15_1935_v1 \
  bash experiments/qwen35_window30_1935_v1/scripts/run_vlms.sh
```

The scripts expect locally installed model environments and do not download model weights automatically.

## Open-source model coverage

The public evaluation entry points cover locally hosted open-source models and open model implementations, including Qwen3-VL, Qwen3.5, Molmo2, Cosmos-Reason2, InternVideo3, Penguin-VL, InternVL, MiniCPM-V, StreamForest, VideoChat-Online, and OneStreamer. Model weights and dataset media must be obtained separately from their respective projects.

Closed-source API and gateway evaluation scripts are not included in this repository.

## Paper and citation

The accompanying paper is **“StreamDriveBench: One Event, Three Tests, One Blind Spot.”** The attached manuscript supplied during preparation is a confidential CVPR review copy and is not redistributed in this repository. An arXiv link and the final author list will be added here after the public submission is available.

```bibtex
@misc{streamdrivebench2027,
  title         = {StreamDriveBench: One Event, Three Tests, One Blind Spot},
  year          = {2027},
  howpublished  = {arXiv preprint},
  note          = {Citation details to be updated with the public arXiv identifier}
}
```

## Acknowledgements

StreamDriveBench builds on open-source evaluation implementations and public driving datasets. Please follow the licenses and citation requirements of each upstream dataset and third-party implementation.
