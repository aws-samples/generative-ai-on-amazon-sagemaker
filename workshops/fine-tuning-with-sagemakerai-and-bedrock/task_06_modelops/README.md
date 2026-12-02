# ModelOps

Work through the ModelOps lifecycle, starting with experiment, train, register, approve, to deploy, anchored by the Amazon SageMaker catalog system of record. Using SageMaker managed MLflow and the catalog within SageMaker AI Studio, you'll build governance in as you go with no end-of-cycle compliance scramble. Training runs auto-catalog with model cards, lineage, and audit trails; you'll discover assets with semantic search, trace lineage with OpenLineage, configure access control, gate promotion on quality and compliance, and publish models across accounts. You'll learn how to trace any endpoint to its dataset, experiment, and approval in seconds.

## Setup

From the repository root, create the virtual environment in the local project directory and install everything:

```bash
uv venv .venv
uv sync
```

Run the scripts and notebook through `uv run`, which uses the project environment without needing to activate it:

```bash
uv run python process.py --env process.yaml
```

To activate the environment in your shell instead:

```bash
source .venv/bin/activate        # bash/zsh
source .venv/bin/activate.fish   # fish
```