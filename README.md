# Beaver

**Better Weaver** - A clean, modular HEP ML training framework.

## Features

- **YAML-only configuration** - No CLI arguments, everything in config files
- **Weaver-compatible data configs** - Use existing weaver data YAML files directly
- **Clean architecture** - One class per file, easy to understand and extend
- **ClearML/MLflow integration** - Built-in experiment tracking
- **Distributed training** - First-class DDP support
- **ONNX export** - Production-ready model export

## Installation

```bash
pip install -e .
```

With optional dependencies:
```bash
pip install -e ".[clearml]"   # ClearML support
pip install -e ".[mlflow]"    # MLflow support
pip install -e ".[all]"       # Everything
```

## Quick Start

### 1. Create a config file

```yaml
# config.yaml
train:
  epochs: 100
  batch_size: 512
  learning_rate: 0.001
  optimizer: adamw
  scheduler: cosine
  checkpoint_dir: ./checkpoints

data:
  config: ./data_config.yaml  # Your weaver-compatible data config
  train_path: "/data/train/*.root"
  val_path: "/data/val/*.root"

model:
  name: particle_transformer
  num_classes: 10
  params:
    num_heads: 8
    num_layers: 8

tracking:
  backend: clearml
  project: jet-classification
```

### 2. Train

```bash
beaver config.yaml
```

### 3. Export to ONNX

```bash
beaver export config.yaml
```

## Data Configuration

Beaver uses the same data config format as weaver:

```yaml
# data_config.yaml
selection: "jet_pt > 200"

inputs:
  pf_features:
    length: 100
    vars:
      - [pfcand_pt, 0, 1, -5, 5, 0]
      - [pfcand_eta, 0, 1, -5, 5, 0]
      - [pfcand_phi, 0, 1, -5, 5, 0]

labels:
  type: simple
  value:
    - label_QCD
    - label_Top
```

## Models

Built-in models:
- `particle_transformer` - Particle Transformer for jet tagging
- `particle_net` - ParticleNet for jet tagging

Register custom models:

```python
from beaver.models import register_model

@register_model("my_model")
class MyModel(nn.Module):
    def __init__(self, num_classes, **kwargs):
        ...
```

## Distributed Training

```bash
torchrun --nproc_per_node=4 -m beaver config.yaml
```

## License

MIT
