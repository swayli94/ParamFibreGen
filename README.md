<!-- PROJECT LOGO -->
<br />
<div align="center">
  <h3 align="center">DiffFT</h3>
  <h3 align="center">A physics-informed generative framework for creating realistic fibre-reinforced composite microstructures with periodic boundaries</h3>

</div>

<!-- Sample Output Image -->
<div align="center">
  <img src="images/training_generation.svg" alt="Generated microstructure" width="60%"/>
</div>

- **Blue circles**: Unrealistic fibre sizes
- **Solid red circles**: Overlapping fibres (physically unrealistic)  
- **Solid green & yellow circles**: Ghost fibres overlapping internal ones (periodicity violation)  

## Table of Contents
- [Introduction](#introduction)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
- [Usage](#usage)
  - [Training](#training)
  - [Generation](#generation)
  - [Jupyter examples](#jupyter-examples)
- [Visual comparison](#visual-comparison)
- [Citation](#citation)
---

## Introduction

This project, **DiffFT**, is developed as a physics-informed, parameterised generative framework for microstructure generation. It addresses key limitations of conventional image-based methods by incorporating physics knowledge and structured fibre-level representations. DiffFT can be used for:

- Correction of unrealistic fibre information in original microstructures  
- Generation of diverse and physically realistic fibre microstructures  
- Automatic enforcement of periodic boundary conditions
---

## Getting Started

### Prerequisites

This project has been tested with:

- Python 3.9 
- PyTorch 1.9
- CUDA-enabled GPU (optional but recommended for better performance)

Create the Conda environment from the provided `environment.yml`:

```bash
conda env create -f environment.yml
```

Activate the environment:

```bash
conda activate pytorch1.9
```

## Usage

### Training
Train a DiffFT model from scratch for generating fibre microstructures.   
Alternatively, choose 'FT' as the model type to train the FTNet for correcting the original CT data.

Use the following command to start training:

```bash
python train.py --gpu_id 0 --model_type DiffFT
```
### Generation
Generate new microstructures.    
Alternatively, use 'FT' as the model type to correct the original CT data.


Use the following command to generate new microstructures:

```bash
python generate.py --gpu_id 0 --model_type DiffFT --load_diffusion_model path/to/diff_model.pth --load_ftnet_model path/to/ftnet_model.pth
 ```

### Jupyter examples
We provide a Jupyter notebook to demonstrate the **training** and **generation** processes using the DiffFT framework:

- `notebooks/01_train_and_infer_demo.ipynb`: demonstrates how to train the model and generate new microstructures using pretrained weights.


> **Note**: Please move this `.ipynb` file **out of the `notebooks/` folder** before running it to avoid potential path issues.

```bash
notebooks/01_train_and_infer_demo.ipynb
```

## Visual comparison 
Visual comparison of original and generated microstructures of a unidirectional carbon fibre-reinforced composite, with different fibre volume fractions and different loss terms
![Generated microstructure](images/comparision.svg)

## Citation
Guo, Rui, Li Runze, Breite Christian, Mehdikhani Mahoor, Swolfs Yentl, and Pinho Silvestre T. Physics-informed parameterised generative model for unidirectional fibre-reinforced microstructures with periodic boundaries. Composites Science and Technology, 111608 (2026).