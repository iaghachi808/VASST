"""
Builds vasst_classifier.ipynb — the Colab training notebook.
Run: python build_notebook.py
Output: ml/vasst_classifier.ipynb
"""
import json
import os

cells = []


def md(*lines):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": "\n".join(lines)})


def code(*lines):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": "\n".join(lines),
    })


# ============================================================
# Title + overview
# ============================================================
md(
    "# VASST Custom Classifier — Training Notebook",
    "",
    "Fine-tunes **MobileNetV3-Small** (ImageNet-pretrained) on the locally-captured Nigerian household dataset.",
    "20 classes, ~60 photos per class, 3 lighting conditions per class.",
    "",
    "**Heavy augmentation pipeline** specifically designed to counter the known dataset biases:",
    "- Same room → ColorJitter + GaussianBlur + RandomErasing",
    "- All centered → RandomResizedCrop with wide scale range",
    "- All clean → RandomErasing + RandomAffine",
    "- Same exact object → MixUp (linear blending forces invariant feature learning)",
    "- Same time of day → ColorJitter brightness/contrast/saturation/hue",
    "- All careful angles → RandomRotation + RandomAffine + TrivialAugmentWide",
    "",
    "**Output:** `vasst_classifier.ptl` (TorchScript Lite for Android, loaded via PyTorch Mobile, same way as `naira_model.ptl` in `CurrencyDetectorProcessor`).",
)

# ============================================================
# Mount Drive
# ============================================================
md("## 1. Mount Google Drive")
code(
    "from google.colab import drive",
    "drive.mount('/content/drive')",
)

# ============================================================
# Imports
# ============================================================
md("## 2. Imports")
code(
    "# HEIC / HEIF support — iPhone photos save as .heic by default",
    "!pip install -q pillow-heif",
    "",
    "import os, random, time",
    "from collections import Counter",
    "from pathlib import Path",
    "",
    "import numpy as np",
    "import torch",
    "import torch.nn as nn",
    "from torch.utils.data import Dataset, DataLoader",
    "from torchvision import transforms, models",
    "from torchvision.utils import make_grid",
    "from PIL import Image",
    "",
    "# Register HEIC opener with PIL — must be called BEFORE any Image.open() on .heic files",
    "from pillow_heif import register_heif_opener",
    "register_heif_opener()",
    "",
    "import matplotlib.pyplot as plt",
    "import seaborn as sns",
    "from sklearn.model_selection import train_test_split",
    "from sklearn.metrics import (",
    "    accuracy_score, precision_score, recall_score, f1_score,",
    "    confusion_matrix, classification_report,",
    ")",
    "from tqdm.notebook import tqdm",
    "",
    "# torchinfo for model summary — pre-installed in Colab",
    "try:",
    "    from torchinfo import summary",
    "except ImportError:",
    "    !pip install -q torchinfo",
    "    from torchinfo import summary",
)

# ============================================================
# Config
# ============================================================
md(
    "## 3. Configuration",
    "",
    "**`DATA_DIR`** must point to the folder that contains class subfolders. Adjust if needed.",
    "Expected structure:",
    "```",
    "VASST_DATASET/",
    "├── Bag/",
    "│   ├── Bright/   (jpeg/jpg/png)",
    "│   ├── Dim/",
    "│   └── Indoor/",
    "├── Bath/",
    "│   ├── ...",
    "...",
    "```",
)
code(
    "# >>> EDIT THIS to wherever your dataset lives in Drive <<<",
    "DATA_DIR = '/content/drive/MyDrive/VASST_DATASET'",
    "",
    "# Output directory — model + labels will be saved here",
    "OUTPUT_DIR = '/content/drive/MyDrive/VASST_DATASET/output'",
    "os.makedirs(OUTPUT_DIR, exist_ok=True)",
    "",
    "# Image + batching",
    "IMAGE_SIZE = 224       # MobileNetV3-Small default",
    "BATCH_SIZE = 32",
    "NUM_WORKERS = 2",
    "",
    "# Two-stage training",
    "EPOCHS_STAGE_1 = 15    # frozen backbone, train classifier head only",
    "EPOCHS_STAGE_2 = 25    # unfreeze last conv blocks + head, lower LR",
    "LR_STAGE_1 = 1e-3",
    "LR_STAGE_2 = 1e-4",
    "WEIGHT_DECAY = 1e-4",
    "",
    "# Regularization",
    "LABEL_SMOOTHING = 0.1  # softens one-hot targets, helps generalization",
    "MIXUP_ALPHA = 0.2      # linear blending strength (0 = off)",
    "MIXUP_PROB = 0.5       # apply MixUp on 50% of training batches",
    "DROPOUT_HEAD = 0.4     # extra dropout on classifier head",
    "",
    "# Split ratios",
    "VAL_RATIO = 0.15",
    "TEST_RATIO = 0.15",
    "",
    "# Classes with fewer than this many photos are DROPPED from training entirely",
    "# (too few samples = test set is unreliable and the model will overfit on them)",
    "MIN_CLASS_COUNT = 30",
    "",
    "# Early stopping",
    "PATIENCE_STAGE_1 = 8",
    "PATIENCE_STAGE_2 = 12",
    "",
    "# Reproducibility",
    "SEED = 42",
    "torch.manual_seed(SEED)",
    "torch.cuda.manual_seed_all(SEED)",
    "np.random.seed(SEED)",
    "random.seed(SEED)",
    "",
    "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')",
    "print(f'Device: {device}')",
    "if device.type == 'cuda':",
    "    print(f'GPU: {torch.cuda.get_device_name(0)}')",
)

# ============================================================
# Dataset class
# ============================================================
md(
    "## 4. Dataset — recursively reads `class/lighting/image.jpg`",
    "",
    "The folder structure has a lighting layer between class and image. This custom `Dataset` walks the tree and infers the class from the top-level directory name.",
)
code(
    "class VASSTDataset(Dataset):",
    "    \"\"\"Reads class/{lighting}/image.* structure. Class label = top-level folder name.\"\"\"",
    "    IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.heic', '.heif'}",
    "",
    "    def __init__(self, root, transform=None, samples=None, class_to_idx=None):",
    "        self.root = root",
    "        self.transform = transform",
    "        if samples is None or class_to_idx is None:",
    "            self.classes, self.class_to_idx, self.samples = self._discover(root)",
    "        else:",
    "            self.class_to_idx = class_to_idx",
    "            self.classes = list(class_to_idx.keys())",
    "            self.samples = samples",
    "",
    "    @classmethod",
    "    def _discover(cls, root):",
    "        classes = sorted([d for d in os.listdir(root)",
    "                          if os.path.isdir(os.path.join(root, d)) and not d.startswith('.')",
    "                          and d.lower() != 'output'])",
    "        class_to_idx = {c: i for i, c in enumerate(classes)}",
    "        samples = []",
    "        for cl in classes:",
    "            class_dir = os.path.join(root, cl)",
    "            for dirpath, _, filenames in os.walk(class_dir):",
    "                for fname in filenames:",
    "                    ext = os.path.splitext(fname)[1].lower()",
    "                    if ext in cls.IMG_EXTS:",
    "                        samples.append((os.path.join(dirpath, fname), class_to_idx[cl]))",
    "        return classes, class_to_idx, samples",
    "",
    "    def __len__(self):",
    "        return len(self.samples)",
    "",
    "    def __getitem__(self, idx):",
    "        path, label = self.samples[idx]",
    "        try:",
    "            img = Image.open(path).convert('RGB')",
    "        except Exception as e:",
    "            print(f'WARN: skipping corrupted {path}: {e}')",
    "            img = Image.new('RGB', (IMAGE_SIZE, IMAGE_SIZE), (0, 0, 0))",
    "        if self.transform:",
    "            img = self.transform(img)",
    "        return img, label",
)

# ============================================================
# Discover dataset
# ============================================================
md("## 5. Discover classes + drop low-count ones + sanity-check counts")
code(
    "# Initial discovery — counts every class folder, no filtering yet",
    "meta = VASSTDataset(DATA_DIR)",
    "all_counts = Counter(label for _, label in meta.samples)",
    "",
    "# Decide which classes have enough photos to train on",
    "keep, dropped = [], []",
    "for cls_name in meta.classes:",
    "    n = all_counts[meta.class_to_idx[cls_name]]",
    "    (keep if n >= MIN_CLASS_COUNT else dropped).append((cls_name, n))",
    "",
    "if dropped:",
    "    print(f'Dropping {len(dropped)} class(es) below MIN_CLASS_COUNT={MIN_CLASS_COUNT}:')",
    "    for name, n in dropped:",
    "        print(f'  - {name} (n={n})')",
    "    print()",
    "",
    "    # Rebuild the dataset with only kept classes, reindexing contiguously",
    "    new_c2i = {name: i for i, (name, _) in enumerate(keep)}",
    "    new_samples = []",
    "    for path, old_label in meta.samples:",
    "        old_name = meta.classes[old_label]",
    "        if old_name in new_c2i:",
    "            new_samples.append((path, new_c2i[old_name]))",
    "    meta = VASSTDataset(DATA_DIR, samples=new_samples, class_to_idx=new_c2i)",
    "",
    "class_names = meta.classes",
    "num_classes = len(class_names)",
    "assert num_classes > 0, 'No classes left after filtering — lower MIN_CLASS_COUNT or shoot more photos.'",
    "",
    "print(f'Final {num_classes} classes: {class_names}')",
    "print(f'Total samples: {len(meta)}')",
    "",
    "# Per-class counts (post-filter)",
    "counts = Counter(label for _, label in meta.samples)",
    "print('\\nPer-class counts:')",
    "for cls_name in class_names:",
    "    n = counts[meta.class_to_idx[cls_name]]",
    "    print(f'  {cls_name:20s} {n:4d}')",
    "",
    "if len(counts) > 1:",
    "    min_count = min(counts.values())",
    "    max_count = max(counts.values())",
    "    print(f'\\nClass-count imbalance: min={min_count}, max={max_count}, ratio={max_count/min_count:.2f}x')",
    "    if max_count / min_count > 2.0:",
    "        print('NOTE: significant imbalance detected — class weights will be applied to the loss.')",
)

# ============================================================
# Augmentation transforms
# ============================================================
md(
    "## 6. Augmentation transforms",
    "",
    "**This is the heart of the notebook.** Each transform is annotated with which dataset bias it counters.",
)
code(
    "NORMALIZE_MEAN = [0.485, 0.456, 0.406]  # ImageNet statistics",
    "NORMALIZE_STD  = [0.229, 0.224, 0.225]",
    "",
    "train_transform = transforms.Compose([",
    "    # Crop a random region and resize — defeats 'all centered, all same distance'",
    "    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.5, 1.0), ratio=(0.75, 1.333)),",
    "",
    "    # Flip — orientation invariance",
    "    transforms.RandomHorizontalFlip(p=0.5),",
    "",
    "    # Rotate + affine — defeats 'careful angle'",
    "    transforms.RandomRotation(degrees=20),",
    "    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), shear=10),",
    "",
    "    # Photometric — defeats 'same time of day, same room lighting'",
    "    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.1),",
    "    transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.3),",
    "    transforms.RandomGrayscale(p=0.05),",
    "",
    "    # TrivialAugmentWide — Google's automated heavy-aug policy",
    "    transforms.TrivialAugmentWide(),",
    "",
    "    transforms.ToTensor(),",
    "    transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),",
    "",
    "    # RandomErasing — cuts a random rectangle out of the image, defeats 'no occlusion'",
    "    transforms.RandomErasing(p=0.4, scale=(0.02, 0.20), ratio=(0.3, 3.3)),",
    "])",
    "",
    "# Eval transform — NO augmentation, just resize + center crop + normalize",
    "eval_transform = transforms.Compose([",
    "    transforms.Resize(int(IMAGE_SIZE * 1.14)),",
    "    transforms.CenterCrop(IMAGE_SIZE),",
    "    transforms.ToTensor(),",
    "    transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),",
    "])",
)

# ============================================================
# Split + dataloaders
# ============================================================
md(
    "## 7. Stratified train / val / test split",
    "",
    "Each class is split independently so the proportion is preserved across train/val/test.",
    "Default: 70% train / 15% val / 15% test.",
)
code(
    "samples = meta.samples",
    "labels = [s[1] for s in samples]",
    "",
    "# First, separate the test set",
    "trainval_samples, test_samples, trainval_lbl, _ = train_test_split(",
    "    samples, labels, test_size=TEST_RATIO, stratify=labels, random_state=SEED)",
    "",
    "# Then split train/val from the remainder",
    "val_ratio_adj = VAL_RATIO / (1.0 - TEST_RATIO)",
    "train_samples, val_samples = train_test_split(",
    "    trainval_samples, test_size=val_ratio_adj, stratify=trainval_lbl, random_state=SEED)",
    "",
    "print(f'Train: {len(train_samples)}  Val: {len(val_samples)}  Test: {len(test_samples)}')",
    "",
    "train_ds = VASSTDataset(DATA_DIR, transform=train_transform,",
    "                        samples=train_samples, class_to_idx=meta.class_to_idx)",
    "val_ds   = VASSTDataset(DATA_DIR, transform=eval_transform,",
    "                        samples=val_samples, class_to_idx=meta.class_to_idx)",
    "test_ds  = VASSTDataset(DATA_DIR, transform=eval_transform,",
    "                        samples=test_samples, class_to_idx=meta.class_to_idx)",
    "",
    "train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,",
    "                          num_workers=NUM_WORKERS, pin_memory=True)",
    "val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,",
    "                          num_workers=NUM_WORKERS, pin_memory=True)",
    "test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,",
    "                          num_workers=NUM_WORKERS, pin_memory=True)",
)

# ============================================================
# Visualize augmented batch
# ============================================================
md(
    "## 8. Visualize an augmented training batch",
    "",
    "**Critical sanity check.** Run this once before training. If the images look unrecognizable, the augmentation is too aggressive — if they look identical to the originals, it's too weak. You want them recognizable but visibly varied.",
)
code(
    "def show_batch(loader, class_names, n=16, title='Augmented training batch'):",
    "    images, labels = next(iter(loader))",
    "    images = images[:n].clone()",
    "    labels = labels[:n]",
    "    mean = torch.tensor(NORMALIZE_MEAN).view(1, 3, 1, 1)",
    "    std = torch.tensor(NORMALIZE_STD).view(1, 3, 1, 1)",
    "    images = images * std + mean",
    "    images = torch.clamp(images, 0, 1)",
    "",
    "    grid = make_grid(images, nrow=4, padding=4)",
    "    plt.figure(figsize=(12, 12))",
    "    plt.imshow(grid.permute(1, 2, 0).numpy())",
    "    plt.title(title + '\\n' + ', '.join([class_names[l] for l in labels.tolist()]),",
    "              fontsize=9)",
    "    plt.axis('off')",
    "    plt.show()",
    "",
    "show_batch(train_loader, class_names, n=16,",
    "           title='Augmented training batch — verify variation looks REAL')",
)

# ============================================================
# Build model
# ============================================================
md(
    "## 9. Build model — MobileNetV3-Small + custom classifier head",
    "",
    "**Why MobileNetV3-Small:** ~2.5M parameters, ~6 MB on device after Lite conversion. Designed for mobile inference on phones like the Samsung Galaxy A22. Uses depthwise-separable convolutions and the hard-swish activation (defeats the vanishing-gradient issue your course slides mentioned with sigmoid).",
    "",
    "**Custom head:** the original classifier head is replaced with a slightly larger one that includes extra dropout, sized for our `num_classes` output classes.",
)
code(
    "def build_model(num_classes, dropout=DROPOUT_HEAD):",
    "    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1",
    "    model = models.mobilenet_v3_small(weights=weights)",
    "    # Replace classifier head — keep MobileNetV3's existing first Linear + Hardswish, replace the tail",
    "    in_features = model.classifier[0].in_features",
    "    model.classifier = nn.Sequential(",
    "        nn.Linear(in_features, 256),",
    "        nn.Hardswish(),",
    "        nn.Dropout(p=dropout, inplace=True),",
    "        nn.Linear(256, num_classes),",
    "    )",
    "    return model",
    "",
    "model = build_model(num_classes).to(device)",
    "summary(model, input_size=(1, 3, IMAGE_SIZE, IMAGE_SIZE), col_names=['input_size', 'output_size', 'num_params', 'trainable'])",
)

# ============================================================
# EarlyStopping + helpers
# ============================================================
md("## 10. EarlyStopping, MixUp, ConfusionMatrix helpers")
code(
    "class EarlyStopping:",
    "    \"\"\"Stops training when val loss stops improving. Snapshots best weights.\"\"\"",
    "    def __init__(self, patience=8, mode='min', delta=0.0, verbose=True):",
    "        self.patience = patience",
    "        self.mode = mode",
    "        self.delta = delta",
    "        self.verbose = verbose",
    "        self.counter = 0",
    "        self.best_score = None",
    "        self.early_stop = False",
    "        self.best_state = None",
    "",
    "    def __call__(self, value, model=None):",
    "        score = -value if self.mode == 'min' else value",
    "        if self.best_score is None:",
    "            self.best_score = score",
    "            self._snapshot(model)",
    "        elif score < self.best_score + self.delta:",
    "            self.counter += 1",
    "            if self.verbose:",
    "                best = -self.best_score if self.mode == 'min' else self.best_score",
    "                print(f'EarlyStopping: {self.counter}/{self.patience} (best={best:.4f})')",
    "            if self.counter >= self.patience:",
    "                self.early_stop = True",
    "        else:",
    "            self.best_score = score",
    "            self.counter = 0",
    "            self._snapshot(model)",
    "",
    "    def _snapshot(self, model):",
    "        if model is not None:",
    "            self.best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}",
    "",
    "    def restore_best(self, model):",
    "        if self.best_state is not None:",
    "            model.load_state_dict(self.best_state)",
    "            if self.verbose:",
    "                print('Restored best weights.')",
)

code(
    "def mixup_data(x, y, alpha=0.2):",
    "    \"\"\"Linearly blends pairs of samples. Forces the model to learn class-discriminative features.\"\"\"",
    "    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0",
    "    idx = torch.randperm(x.size(0), device=x.device)",
    "    mixed_x = lam * x + (1 - lam) * x[idx]",
    "    return mixed_x, y, y[idx], lam",
    "",
    "def mixup_loss(loss_fn, logits, y_a, y_b, lam):",
    "    return lam * loss_fn(logits, y_a) + (1 - lam) * loss_fn(logits, y_b)",
    "",
    "def plot_confusion_matrix(cm, class_names, title='Confusion Matrix', normalize=False, figsize=(13, 11)):",
    "    if normalize:",
    "        cm = cm.astype('float') / cm.sum(axis=1, keepdims=True).clip(min=1e-9)",
    "        fmt = '.2f'",
    "    else:",
    "        fmt = 'd'",
    "    plt.figure(figsize=figsize)",
    "    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',",
    "                xticklabels=class_names, yticklabels=class_names,",
    "                cbar=True, square=True)",
    "    plt.xlabel('Predicted'); plt.ylabel('Actual')",
    "    plt.title(title)",
    "    plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0)",
    "    plt.tight_layout()",
    "    plt.show()",
)

# ============================================================
# Train + val step
# ============================================================
md("## 11. Train + validation step functions")
code(
    "def train_step(model, loader, loss_fn, optimizer, device, mixup_alpha=0.0, mixup_prob=0.5):",
    "    model.train()",
    "    running_loss = 0.0",
    "    all_labels, all_preds = [], []",
    "    for x, y in loader:",
    "        x = x.to(device, non_blocking=True)",
    "        y = y.to(device, non_blocking=True)",
    "        use_mixup = (mixup_alpha > 0) and (np.random.rand() < mixup_prob)",
    "        if use_mixup:",
    "            x, y_a, y_b, lam = mixup_data(x, y, mixup_alpha)",
    "            logits = model(x)",
    "            loss = mixup_loss(loss_fn, logits, y_a, y_b, lam)",
    "        else:",
    "            logits = model(x)",
    "            loss = loss_fn(logits, y)",
    "        optimizer.zero_grad()",
    "        loss.backward()",
    "        optimizer.step()",
    "        running_loss += loss.item() * x.size(0)",
    "        preds = logits.argmax(dim=1)",
    "        all_labels.extend(y.detach().cpu().numpy())",
    "        all_preds.extend(preds.detach().cpu().numpy())",
    "    epoch_loss = running_loss / len(loader.dataset)",
    "    metrics = {",
    "        'accuracy': accuracy_score(all_labels, all_preds) * 100,",
    "        'precision': precision_score(all_labels, all_preds, average='macro', zero_division=0),",
    "        'recall': recall_score(all_labels, all_preds, average='macro', zero_division=0),",
    "        'f1': f1_score(all_labels, all_preds, average='macro', zero_division=0),",
    "    }",
    "    return epoch_loss, metrics",
    "",
    "def val_step(model, loader, loss_fn, device):",
    "    model.eval()",
    "    running_loss = 0.0",
    "    all_labels, all_preds = [], []",
    "    with torch.no_grad():",
    "        for x, y in loader:",
    "            x = x.to(device, non_blocking=True)",
    "            y = y.to(device, non_blocking=True)",
    "            logits = model(x)",
    "            loss = loss_fn(logits, y)",
    "            running_loss += loss.item() * x.size(0)",
    "            preds = logits.argmax(dim=1)",
    "            all_labels.extend(y.cpu().numpy())",
    "            all_preds.extend(preds.cpu().numpy())",
    "    epoch_loss = running_loss / len(loader.dataset)",
    "    metrics = {",
    "        'accuracy': accuracy_score(all_labels, all_preds) * 100,",
    "        'precision': precision_score(all_labels, all_preds, average='macro', zero_division=0),",
    "        'recall': recall_score(all_labels, all_preds, average='macro', zero_division=0),",
    "        'f1': f1_score(all_labels, all_preds, average='macro', zero_division=0),",
    "        'confusion_matrix': confusion_matrix(all_labels, all_preds, labels=list(range(num_classes))),",
    "        'labels': all_labels,",
    "        'preds': all_preds,",
    "    }",
    "    return epoch_loss, metrics",
)

# ============================================================
# Train loop
# ============================================================
md("## 12. Training loop with two-stage support")
code(
    "def train(model, train_loader, val_loader, optimizer, loss_fn, scheduler, epochs,",
    "          device, mixup_alpha=0.0, mixup_prob=0.5, patience=8, stage_name=''):",
    "    history = {'train_loss': [], 'val_loss': [],",
    "               'train_metrics': [], 'val_metrics': []}",
    "    early = EarlyStopping(patience=patience, mode='min', verbose=True)",
    "    for epoch in tqdm(range(epochs), desc=stage_name):",
    "        tl, tm = train_step(model, train_loader, loss_fn, optimizer, device,",
    "                            mixup_alpha=mixup_alpha, mixup_prob=mixup_prob)",
    "        vl, vm = val_step(model, val_loader, loss_fn, device)",
    "        if scheduler is not None:",
    "            scheduler.step()",
    "        history['train_loss'].append(tl)",
    "        history['val_loss'].append(vl)",
    "        history['train_metrics'].append(tm)",
    "        history['val_metrics'].append(vm)",
    "        print(f'[{stage_name}] {epoch+1}/{epochs} | '",
    "              f'Train L={tl:.4f} Acc={tm[\"accuracy\"]:.2f}% F1={tm[\"f1\"]:.3f} | '",
    "              f'Val L={vl:.4f} Acc={vm[\"accuracy\"]:.2f}% F1={vm[\"f1\"]:.3f}')",
    "        early(vl, model=model)",
    "        if early.early_stop:",
    "            print('Early stopping triggered.')",
    "            break",
    "    early.restore_best(model)",
    "    return history",
)

# ============================================================
# Class weights
# ============================================================
md(
    "## 13. Class weights for the loss",
    "",
    "If any class has way fewer photos than others, weight the loss to prevent the model from ignoring the rare class.",
)
code(
    "# Compute inverse-frequency class weights from training counts",
    "train_counts = Counter(label for _, label in train_samples)",
    "weights = torch.tensor([1.0 / max(train_counts[i], 1) for i in range(num_classes)],",
    "                       dtype=torch.float32)",
    "weights = weights / weights.mean()  # normalize so mean is 1.0",
    "weights = weights.to(device)",
    "",
    "print('Class weights (1.0 = average):')",
    "for cls_name in class_names:",
    "    i = meta.class_to_idx[cls_name]",
    "    print(f'  {cls_name:20s}  weight={weights[i].item():.3f}  (n={train_counts[i]})')",
    "",
    "loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=LABEL_SMOOTHING)",
)

# ============================================================
# Stage 1
# ============================================================
md(
    "## 14. Stage 1 — train classifier head only (backbone frozen)",
    "",
    "Backbone weights are kept at their ImageNet-pretrained values. Only the new classifier head learns. This is the standard transfer-learning first phase — fast, stable, gets the head into a reasonable initialization before any backbone fine-tuning.",
)
code(
    "# Freeze backbone",
    "for p in model.features.parameters():",
    "    p.requires_grad = False",
    "for p in model.classifier.parameters():",
    "    p.requires_grad = True",
    "",
    "trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)",
    "total = sum(p.numel() for p in model.parameters())",
    "print(f'Stage 1 — trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)')",
    "",
    "optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),",
    "                              lr=LR_STAGE_1, weight_decay=WEIGHT_DECAY)",
    "scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_STAGE_1)",
    "",
    "history_1 = train(model, train_loader, val_loader, optimizer, loss_fn, scheduler,",
    "                   epochs=EPOCHS_STAGE_1, device=device,",
    "                   mixup_alpha=MIXUP_ALPHA, mixup_prob=MIXUP_PROB,",
    "                   patience=PATIENCE_STAGE_1, stage_name='Stage 1')",
    "",
    "# Checkpoint — survive Colab disconnect",
    "import pickle",
    "torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, 'stage1_weights.pt'))",
    "with open(os.path.join(OUTPUT_DIR, 'stage1_history.pkl'), 'wb') as f:",
    "    pickle.dump(history_1, f)",
    "print('Stage 1 checkpoint saved.')",
)

# ============================================================
# Stage 2
# ============================================================
md(
    "## 15. Stage 2 — fine-tune the last conv blocks",
    "",
    "Unfreeze the last 3 inverted-residual blocks of the MobileNetV3 backbone. Lower learning rate (1e-4) so the pretrained features aren't destroyed. This is where the model actually learns to discriminate your specific 20 classes.",
)
code(
    "# Unfreeze last 3 blocks of features + classifier head",
    "for p in model.parameters():",
    "    p.requires_grad = False",
    "for p in model.features[-3:].parameters():",
    "    p.requires_grad = True",
    "for p in model.classifier.parameters():",
    "    p.requires_grad = True",
    "",
    "trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)",
    "print(f'Stage 2 — trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)')",
    "",
    "optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),",
    "                              lr=LR_STAGE_2, weight_decay=WEIGHT_DECAY)",
    "scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_STAGE_2)",
    "",
    "history_2 = train(model, train_loader, val_loader, optimizer, loss_fn, scheduler,",
    "                   epochs=EPOCHS_STAGE_2, device=device,",
    "                   mixup_alpha=MIXUP_ALPHA, mixup_prob=MIXUP_PROB,",
    "                   patience=PATIENCE_STAGE_2, stage_name='Stage 2')",
    "",
    "# Checkpoint — survive Colab disconnect + save .ptl immediately",
    "import pickle",
    "from torch.utils.mobile_optimizer import optimize_for_mobile",
    "torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, 'stage2_weights.pt'))",
    "with open(os.path.join(OUTPUT_DIR, 'stage2_history.pkl'), 'wb') as f:",
    "    pickle.dump(history_2, f)",
    "model.eval()",
    "example_cpu = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE)",
    "traced_cp = torch.jit.trace(model.cpu(), example_cpu)",
    "optimize_for_mobile(traced_cp)._save_for_lite_interpreter(",
    "    os.path.join(OUTPUT_DIR, 'vasst_classifier.ptl'))",
    "with open(os.path.join(OUTPUT_DIR, 'vasst_labels.txt'), 'w') as f:",
    "    f.write('\\n'.join(class_names))",
    "model.to(device)  # move back for any subsequent cells",
    "print(f'Stage 2 checkpoint + .ptl + labels saved to {OUTPUT_DIR}')",
)

# ============================================================
# Plot history
# ============================================================
md("## 16. Training curves")
code(
    "def plot_history(*histories, names=None):",
    "    if names is None:",
    "        names = [f'Stage {i+1}' for i in range(len(histories))]",
    "    fig, axes = plt.subplots(1, 2, figsize=(15, 5))",
    "    offset = 0",
    "    for hist, name in zip(histories, names):",
    "        epochs = list(range(offset + 1, offset + 1 + len(hist['train_loss'])))",
    "        axes[0].plot(epochs, hist['train_loss'], label=f'{name} train', marker='o')",
    "        axes[0].plot(epochs, hist['val_loss'], label=f'{name} val', marker='s')",
    "        axes[1].plot(epochs, [m['accuracy'] for m in hist['train_metrics']], label=f'{name} train', marker='o')",
    "        axes[1].plot(epochs, [m['accuracy'] for m in hist['val_metrics']], label=f'{name} val', marker='s')",
    "        if offset > 0:",
    "            axes[0].axvline(offset + 0.5, color='gray', linestyle='--', alpha=0.5)",
    "            axes[1].axvline(offset + 0.5, color='gray', linestyle='--', alpha=0.5)",
    "        offset += len(hist['train_loss'])",
    "    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')",
    "    axes[0].set_title('Loss'); axes[0].legend(); axes[0].grid(alpha=0.3)",
    "    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy (%)')",
    "    axes[1].set_title('Accuracy'); axes[1].legend(); axes[1].grid(alpha=0.3)",
    "    plt.tight_layout()",
    "    plt.show()",
    "",
    "plot_history(history_1, history_2, names=['Stage 1', 'Stage 2'])",
)

# ============================================================
# Final eval
# ============================================================
md(
    "## 17. Final evaluation on the held-out test set",
    "",
    "**This is the number you'll report in Ch 5.** The test set was never used during training or validation.",
    "",
    "Look at the confusion matrix:",
    "- Diagonal = correct predictions (want this dark)",
    "- Off-diagonal = confusions (look for: `Bed/Beddings/Pillow` trio, `Book/Laptop/Keyboard` trio, `Phone/Mouse/Charger` similar small dark objects)",
    "- A class with very low recall = collect more photos of it next iteration",
)
code(
    "print('=' * 60)",
    "print('FINAL TEST EVALUATION')",
    "print('=' * 60)",
    "test_loss, test_metrics = val_step(model, test_loader, loss_fn, device)",
    "print(f'Test loss     : {test_loss:.4f}')",
    "print(f'Test accuracy : {test_metrics[\"accuracy\"]:.2f}%')",
    "print(f'Test macro F1 : {test_metrics[\"f1\"]:.3f}')",
    "print(f'Test macro precision: {test_metrics[\"precision\"]:.3f}')",
    "print(f'Test macro recall   : {test_metrics[\"recall\"]:.3f}')",
    "",
    "print('\\nPer-class report:')",
    "print(classification_report(test_metrics['labels'], test_metrics['preds'],",
    "                            target_names=class_names, digits=3, zero_division=0))",
    "",
    "plot_confusion_matrix(test_metrics['confusion_matrix'], class_names,",
    "                      title=f'Test confusion matrix (acc={test_metrics[\"accuracy\"]:.1f}%)',",
    "                      normalize=False)",
    "",
    "plot_confusion_matrix(test_metrics['confusion_matrix'], class_names,",
    "                      title='Normalized — per-row',",
    "                      normalize=True)",
)

# ============================================================
# Convert to TorchScript Lite
# ============================================================
md(
    "## 18. Convert to TorchScript Lite for Android",
    "",
    "Produces `vasst_classifier.ptl`, loaded on Android via `LiteModuleLoader.load()` — same pattern as `naira_model.ptl` in `CurrencyDetectorProcessor.kt`.",
)
code(
    "from torch.utils.mobile_optimizer import optimize_for_mobile",
    "",
    "model.eval()",
    "example = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE)",
    "",
    "# Trace and optimize",
    "traced = torch.jit.trace(model.cpu(), example)",
    "traced_opt = optimize_for_mobile(traced)",
    "",
    "model_path = os.path.join(OUTPUT_DIR, 'vasst_classifier.ptl')",
    "labels_path = os.path.join(OUTPUT_DIR, 'vasst_labels.txt')",
    "",
    "traced_opt._save_for_lite_interpreter(model_path)",
    "with open(labels_path, 'w') as f:",
    "    f.write('\\n'.join(class_names))",
    "",
    "print(f'Model  : {model_path}  ({os.path.getsize(model_path) / 1e6:.2f} MB)')",
    "print(f'Labels : {labels_path}')",
    "print(f'Classes ({num_classes}): {class_names}')",
)

# ============================================================
# Sanity check
# ============================================================
md(
    "## 19. Sanity check — load `.ptl` and predict on a test image",
    "",
    "Confirms the saved model matches the in-memory model. If this predicts wrong vs the live model, something went wrong during conversion.",
)
code(
    "loaded = torch.jit.load(model_path)",
    "loaded.eval()",
    "",
    "# Pick a random test sample",
    "import random as rnd",
    "sample_path, sample_label = rnd.choice(test_samples)",
    "img = Image.open(sample_path).convert('RGB')",
    "x = eval_transform(img).unsqueeze(0)",
    "",
    "with torch.no_grad():",
    "    logits = loaded(x)",
    "    probs = torch.softmax(logits, dim=1)",
    "    top3 = probs.topk(min(3, num_classes), dim=1)",
    "",
    "print(f'Image : {sample_path}')",
    "print(f'True  : {class_names[sample_label]}')",
    "print('Top-3 predictions:')",
    "for i in range(min(3, num_classes)):",
    "    cls = class_names[top3.indices[0][i].item()]",
    "    p = top3.values[0][i].item() * 100",
    "    print(f'  {cls:20s} {p:5.1f}%')",
    "",
    "plt.figure(figsize=(5, 5))",
    "plt.imshow(img)",
    "predicted = class_names[top3.indices[0][0].item()]",
    "conf = top3.values[0][0].item() * 100",
    "color = 'green' if predicted == class_names[sample_label] else 'red'",
    "plt.title(f'True: {class_names[sample_label]}  |  Pred: {predicted} ({conf:.1f}%)',",
    "          color=color)",
    "plt.axis('off')",
    "plt.show()",
)

# ============================================================
# Download instructions
# ============================================================
md(
    "## 20. Next steps",
    "",
    "1. Download `vasst_classifier.ptl` and `vasst_labels.txt` from the OUTPUT_DIR (visible in Colab's file panel, or via Drive).",
    "2. Drop both files into the Android project at `app/src/main/assets/`.",
    "3. I'll wire them into a new `CustomClassifierProcessor.kt` that runs as the second-pass labeler in `ObjectDetectorProcessor` — high-confidence overrides the 631-class Google label, low-confidence falls back.",
    "4. Then run the Day 5-6 ablation: filter ON/OFF × custom model ON/OFF × etc.",
)

# ============================================================
# Build the JSON
# ============================================================
nb = {
    "cells": cells,
    "metadata": {
        "colab": {"provenance": []},
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vasst_classifier.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print(f"Wrote {out_path}  ({len(cells)} cells, {os.path.getsize(out_path)} bytes)")
