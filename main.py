'''
Vincent Yim
ECE 556: Applying Prune and Fine-tuning concepts
This is the main script to train, test, and evaluate 
the performances of the pruning and quantization concepts learned in the
class. Data sampling and organization method is identical:
https://www.kaggle.com/muhammadfaizan65.
This script runs on the training machine side of the pipeline.

Note on the pruning concepts: I tried to import the pruning implementation
from assignment 1, but had difficulties making the weight pruning work on
YOLO architectures. Therefore, I'm using torche's library to apply the concepts.
The pipeline proves the concept though I have not implemented it from scratch.
It's unclear whether it is required from the project requirements.
'''


import os
import cv2
import copy
import time
from copy import deepcopy
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
from sklearn.model_selection import train_test_split
import wandb
from ultralytics import YOLO
import torch
import torch_pruning as tp
from ultralytics.nn.modules import Detect, C2f, Conv, Bottleneck
import torch.nn as nn
from typing import Union, List
import torch.nn.utils.prune as prune
from torch.ao.quantization import (
    get_default_qconfig_mapping,
    QConfigMapping,
)
from torch.ao.quantization import quantize_dynamic

# Paths
train_img_path = "train/images/"
train_lbl_path = "train/labels/"
valid_img_path = "valid/images/"
valid_lbl_path = "valid/labels/"
test_img_path  = "test/images/"
test_lbl_path  = "test/labels/"
model_path     = "kaggle/input/martianlunar-crater-detection-dataset/best.pt"
data_yaml_path = "data.yaml"

# Data Preprocessing
def load_labels(label_path):
    label_files = os.listdir(label_path)
    data = []
    classes = set()
    for file in label_files:
        with open(os.path.join(label_path, file), 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = list(map(float, line.strip().split()))
                data.append([file, *parts])
                classes.add(int(parts[0]))
    df = pd.DataFrame(data, columns=['file', 'class', 'x_center', 'y_center', 'width', 'height'])
    return df, sorted(classes)

train_labels, train_classes = load_labels(train_lbl_path)
valid_labels, valid_classes = load_labels(valid_lbl_path)
test_labels, test_classes   = load_labels(test_lbl_path)

# Get all unique classes
all_classes = sorted(set(train_classes + valid_classes + test_classes))
class_names = [f'class_{i}' for i in all_classes]

# Display first few rows of the labels
'''
print("Train Labels")
print(train_labels.head())
print("\nValidation Labels")
print(valid_labels.head())
print("\nTest Labels")
print(test_labels.head())
'''

# Create data.yaml
data_yaml_content = f"""
train: {train_img_path}
val: {valid_img_path}
test: {test_img_path}

nc: {len(all_classes)}  # number of classes
names: {class_names}  # class names
"""


with open(data_yaml_path, 'w') as f:
    f.write(data_yaml_content)

# Plotting distribution of bounding box sizes
def plot_bounding_box_distribution(labels, title):
    labels['area'] = labels['width'] * labels['height']
    plt = px.histogram(labels, x='area', nbins=50, title=title)
    plt.show()
'''
# Display Area distribution
plot_bounding_box_distribution(train_labels, 'Train Bounding Box Area Distribution')
plot_bounding_box_distribution(valid_labels, 'Validation Bounding Box Area Distribution')
plot_bounding_box_distribution(test_labels, 'Test Bounding Box Area Distribution')
'''

# Image Preprocessing and Visualization
def visualize_sample_images(image_path, label_df, n_samples=5):
    image_files = os.listdir(image_path)[:n_samples]
    for img_file in image_files:
        img_path = os.path.join(image_path, img_file)
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        fig, ax = plt.subplots(1, 1, figsize=(10, 10))
        ax.imshow(img)
        
        labels = label_df[label_df['file'] == img_file]
        for _, label in labels.iterrows():
            x_center = int(label['x_center'] * img.shape[1])
            y_center = int(label['y_center'] * img.shape[0])
            width = int(label['width'] * img.shape[1])
            height = int(label['height'] * img.shape[0])
            x_min = x_center - width // 2
            y_min = y_center - height // 2
            
            rect = plt.Rectangle((x_min, y_min), width, height, edgecolor='red', facecolor='none', linewidth=2)
            ax.add_patch(rect)
        
        plt.title(f'Sample Image: {img_file}')
        plt.axis('off')
        plt.show()

'''
Base Model: yolov8n_base.pt
Pruned Model: yolov8n_pruned.pt
Fine-tuned Model: yolov8n_pruned_ft.pt
Quantized fine-tuned Model: yolov8n_pruned_qint8.pt
'''

def count_sparsity(model):
    """Return (total_weights, zero_weights, sparsity_pct) over Conv2d + Linear weights."""
    total, zeros = 0, 0
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            w = m.weight.data
            total += w.numel()
            zeros += (w == 0).sum().item()
    return total, zeros, 100.0 * zeros / total if total else 0.0


def measure_latency(yolo_model, device="mps", n_warmup=5, n_runs=30, imgsz=640):
    """Average forward-pass latency in ms."""
    m = yolo_model.model.to(device).eval()
    x = torch.randn(1, 3, imgsz, imgsz, device=device)
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = m(x)
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            _ = m(x)
        if device == "mps":
            torch.mps.synchronize()
        elif device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
    return 1000.0 * (t1 - t0) / n_runs


def file_size_mb(path):
    return os.path.getsize(path) / (1024 ** 2)




# Display Images:
""" visualize_sample_images(train_img_path, train_labels)
visualize_sample_images(valid_img_path, valid_labels)
visualize_sample_images(test_img_path, test_labels) """

model_base = YOLO('yolov8n.pt')
model_base.train(data=data_yaml_path, epochs=50, device="mps")
n_layers, n_params, _, n_gflops = model_base.info(detailed=False, verbose=True)
total_b, zeros_b, sparsity_b = count_sparsity(model_base.model)
latency_b = measure_latency(model_base, device="mps")

torch.save(
    {'model': deepcopy(model_base.model).cpu().half(),
     'ema': None, 'updates': 0, 'optimizer': None,
     'train_args': {}, 'date': '', 'version': ''},
    'yolov8n_base.pt',
)
size_b = file_size_mb('yolov8n_base.pt')

print("\n=========== BASE MODEL ===========")
print(f"Parameters:        {n_params:,}")
print(f"Non-zero params:   {total_b - zeros_b:,}")
print(f"GMACs:             {n_gflops / 2:.2f}")
print(f"Sparsity:          {sparsity_b:.2f}%")
print(f"File size:         {size_b:.2f} MB")
print(f"Latency (ms/img):  {latency_b:.2f}")
print("==================================\n")


# Unstructured pruning

pytorch_model = model_base.model
parameters_to_prune = [
    (m, 'weight') for m in pytorch_model.modules()
    if isinstance(m, (nn.Conv2d, nn.Linear))
]
prune.global_unstructured(
    parameters_to_prune,
    pruning_method=prune.L1Unstructured,
    amount=0.3,
)

# Save for final comparison
torch.save(
    {'model': deepcopy(pytorch_model).cpu().half(),
     'ema': None, 'updates': 0, 'optimizer': None,
     'train_args': {}, 'date': '', 'version': ''},
    'yolov8n_pruned.pt',
)

# Fine-tune the pruned model

model_pruned = YOLO('yolov8n_pruned.pt')
model_pruned_ft = deepcopy(model_pruned)
new_params = [
    (m, 'weight') for m in model_pruned_ft.model.modules()
    if isinstance(m, (nn.Conv2d, nn.Linear))
]

# Mask the pruned/0-weights
masks = {}
for name, m in model_pruned_ft.model.named_modules():
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        masks[name] = (m.weight.data != 0).float()


def apply_masks_to_model(model):
    for name, m in model.named_modules():
        if name in masks:
            with torch.no_grad():
                m.weight.data.mul_(masks[name].to(m.weight.device))


def apply_masks_batch(trainer):
    apply_masks_to_model(trainer.model)
    if hasattr(trainer, 'ema') and trainer.ema is not None:
        apply_masks_to_model(trainer.ema.ema)


def apply_masks_end(trainer):
    apply_masks_to_model(trainer.model)
    if hasattr(trainer, 'ema') and trainer.ema is not None:
        apply_masks_to_model(trainer.ema.ema)


model_pruned_ft.add_callback('on_train_batch_end', apply_masks_batch)
model_pruned_ft.add_callback('on_train_end', apply_masks_end)

# Fined tuned after the mask application
model_pruned_ft.train(
    data=data_yaml_path,
    epochs=30,
    device="mps",
    lr0=0.001,
)

# Save the fined-tuned model
torch.save(
    {'model': deepcopy(model_pruned_ft.model).cpu().half(),
     'ema': None, 'updates': 0, 'optimizer': None,
     'train_args': {}, 'date': '', 'version': ''},
    'yolov8n_pruned_ft.pt',
)

# Sanity check and comparison: sparsity should be identical
n_layers_p, n_params_p, _, n_gflops_p = model_pruned.info(detailed=False, verbose=True)
total_p, zeros_p, sparsity_p = count_sparsity(model_pruned.model)
latency_p = measure_latency(model_pruned, device="mps")
size_p    = file_size_mb('yolov8n_pruned.pt')

print("\n=========== PRUNED MODEL ===========")
results = model_pruned.val(data=data_yaml_path)
print(f"Parameters:        {n_params_p:,}")
print(f"Non-zero params:   {total_p - zeros_p:,}")
print(f"GMACs:             {n_gflops_p / 2:.2f}")
print(f"Sparsity:          {sparsity_p:.2f}%")
print(f"File size:         {size_p:.2f} MB")
print(f"Latency (ms/img):  {latency_p:.2f}")
print("====================================\n")


n_layers_p, n_params_p, _, n_gflops_p = model_pruned_ft.info(detailed=False, verbose=True)
total_p, zeros_p, sparsity_p = count_sparsity(model_pruned_ft.model)
latency_p = measure_latency(model_pruned_ft, device="mps")
size_p    = file_size_mb('yolov8n_pruned_ft.pt')

print("\n=========== PRUNE-FTuned MODEL ===========")
results = model_pruned_ft.val(data=data_yaml_path)
print(f"Parameters:        {n_params_p:,}")
print(f"Non-zero params:   {total_p - zeros_p:,}")
print(f"GMACs:             {n_gflops_p / 2:.2f}")
print(f"Sparsity:          {sparsity_p:.2f}%")
print(f"File size:         {size_p:.2f} MB")
print(f"Latency (ms/img):  {latency_p:.2f}")
print("====================================\n")

'''
Quantization qint8
Need to convert it to the ONNX then apply quantizaiton
'''
model_ft = YOLO('yolov8n_pruned_ft.pt').model
quantized_model = quantize_dynamic(
    model_ft,
    qconfig_spec={torch.nn.Linear, torch.nn.Conv2d},
    dtype=torch.qint8,
)

torch.save(
    {'model': deepcopy(quantized_model).cpu().half(),
     'ema': None, 'updates': 0, 'optimizer': None,
     'train_args': {}, 'date': '', 'version': ''},
    'yolov8n_qint8.pt',
)