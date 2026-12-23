# Contextual Linear Activation Steering of Language Models

Official implementation of [Contextual Linear Activation Steering](https://arxiv.org/abs/2604.24693) (CLAS), a method that makes activation steering context-dependent.

<p align="center">
  <img src="https://arxiv.org/html/2604.24693/json-steering.svg" alt="CLAS overview">
</p>

## Overview

Activation steering is a technique for changing the behavior of a model by adding a vector to its activations at inference. The direction of this vector corresponds to a behavior (reasoning, a persona, refusal, etc.), and its magnitude corresponds to the steering strength, which controls how strongly to elicit the behavior. Most existing steering methods apply the same strength to every input, regardless of how much steering each input requires.

CLAS instead learns a sensing vector that maps the activations of each input to a context-dependent steering strength. By decoupling which direction to steer from how much to steer, CLAS enables adaptive steering, where the steering strength varies per input, and selective steering, where only relevant inputs are steered. Our results show that this greatly improves the accuracy, reliability, and generality of activation steering.

### Key features

- **Works with any steering vector.** CLAS is compatible with any existing steering vector (difference-in-means, linear probes, PCA, SAEs, etc.).
- **Fast tuning.** Most methods tune the steering strength and other hyperparameters via a costly grid search over model generations. CLAS instead learns the sensing vector via gradient methods (e.g., SFT), which is much faster than sweeping over model generations.
- **Multi-behavior steering.** CLAS extends naturally to steering toward multiple behaviors simultaneously (subspace steering) by learning multiple sensing vectors at each block. In contrast to steering with a fixed combination of vectors, which collapses to a single fixed vector, CLAS steers adaptively and selectively within the subspace spanned by the steering vectors.

## Installation

Requirements:
- Python >= 3.10

```bash
pip install -r requirements.txt
```

## Usage

Example commands to reproduce our experiments. Before running the commands below, set `ROOT` in `scripts/__import__.py` to the path of this project. Then run the following commands from the `scripts` directory.

### Probing
    sh slum/Llama-3.2-1B-Instruct/01_probe.sh
Train activation probes to extract steering directions (results written to `directions` by default). The default probe is [RFM](https://github.com/aradha/recursive_feature_machines).

### Tuning
    SLURM_ARRAY_TASK_ID=2 sh slum/Llama-3.2-1B-Instruct/03_tunep.sh
Learn a mapping from model activations to context-dependent steering coefficients (results written to `coefficients` by default).

### Generation
    SLURM_ARRAY_TASK_ID=3 sh slum/Llama-3.2-1B-Instruct/04_generatep.sh
Generate steered model completions (results written to `coefficients` by default).

### Evaluation
    python 05_judge.py
Evaluate the steered outputs (e.g., reasoning, persona, refusal, etc.). Note: OpenAI API key is required to run this script.

## Citation

If you find this work useful, please consider citing

```bibtex
@misc{hsu2026contextuallinearactivationsteering,
    title={Contextual Linear Activation Steering of Language Models},
    author={Brandon Hsu and Daniel Beaglehole and Adityanarayanan Radhakrishnan and Mikhail Belkin},
    year={2026},
    eprint={2604.24693},
    archivePrefix={arXiv},
    primaryClass={cs.CL},
    url={https://arxiv.org/abs/2604.24693},
}
```