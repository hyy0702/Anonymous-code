# MeFFNet: Geometry-Aware Meta-Learning for Few-Shot Molecular Property Prediction

This repository contains the official PyTorch implementation for the paper "MeFFNet: Geometry-Aware Meta-Learning for Few-Shot Molecular Property Prediction".

Our framework introduces the Layer-wise Step-wise Learning Rate (LSLR) to effectively filter high-frequency geometric noise and resolve the "force field space confusion" in 3D molecular few-shot learning.

---

## 1. Environment Setup

We highly recommend using [Anaconda](https://www.anaconda.com/) to manage the environment. Please ensure you have CUDA installed on your system.

```bash
# Create a new conda environment
conda create -n meffnet python=3.8
conda activate meffnet

# Install PyTorch and PyTorch Geometric (Adjust CUDA version cu113 according to your machine)
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1 --extra-index-url https://download.pytorch.org/whl/cu113
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv torch-geometric -f https://data.pyg.org/whl/torch-1.12.1+cu113.html

# Install RDKit for molecular processing
conda install -c conda-forge rdkit

# Install other dependencies
pip install numpy pandas scikit-learn tqdm matplotlib seaborn
```

## 2. Dataset Preparation

We evaluate MeFFNet on 12 datasets from the [MoleculeNet](https://www.google.com/url?sa=E&q=https%3A%2F%2Fmoleculenet.org%2F) benchmark.

* The raw datasets will be automatically downloaded and processed using RDKit when you run the training script for the first time.
* Processed cache files (.pt) will be saved in the specified --preprocessed\_dir (e.g., ./lipo\_processed/) to speed up future training processes.

## 3. Scaffold Splitting

To rigorously evaluate the Out-Of-Distribution (OOD) generalization capability of the model under few-shot scenarios, the datasets must be split based on Murcko Scaffolds before training.

Run the scaffold splitting script to partition the tasks into disjoint training, validation, and testing sets based on their molecular scaffolds:

```bash
# Example: Generate scaffold splits for the BACE dataset
python data_preprocess/classification_processed.py --dataset bace --csv ./datas/bace/bace.csv --out_dir ./bace_processed --min_group_size 24 --fallback_chunk 60 --max_task_size 40 > results/preprocess_bace.log &
```

## 4. Training

To train MeFFNet on a specific dataset (e.g., ​BACE​) under the few-shot scaffold-split setting, run the following command:

```bash
python -u main_reg.py --datasource=bace --preprocessed_dir ./bace_processed --logdir ./checkpoints_all/checkpoints_bace/checkpoint_bace_schnet --model_name ffinet --task_type classification --eval_metric auc --feature_per_layer 66 256 256 --num_heads 4 --pred_hidden_dim 512 --hid_dim 256 --train 1 --metatrain_iterations 500 --num_tasks 1 --test_sup_num 10 --meta_lr 0.0005 --update_lr 0.005 --num_updates 1 --test_num_updates 10 --dropout 0.2 --pred_dropout 0.4 --weight_decay 0.0005 --second_order 1 --first_order_to_second_order_epoch 0 > results/ffinet_bace_t1.log &
```
