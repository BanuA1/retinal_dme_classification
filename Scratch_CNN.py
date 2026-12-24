import os
import json
import copy
from datetime import datetime
from pathlib import Path
from PIL import Image
from PIL import ImageOps
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm


import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_auc_score,
    roc_curve,
    auc,
)

# ==========================================
# 1. CONFIGURATION
# ==========================================
CONFIG = {
    "data_dir": "Kermany_DME_vs_NonDME_Original",  # Primary dataset with train/, val/, test/
    "external_test_dir": "OCTDL_Frozen_Test_Set",  # External dataset with NOT_DME/ or NORM/, DME/ (set None to skip)
    "output_dir": "./results",                   # Folder for checkpoints, plots, and reports
    "save_path": "./results/best_dme_octnet.pth",
    "img_size": (224, 224),                      # Crops and fills to this size (Height, Width)
    "batch_size": 4,                             # Physical batch size for GPU VRAM
    "accum_steps": 4,                            # Gradient accumulation (4 * 4 = 16 effective batch)
    "epochs": 40,
    "lr": 0.0017059245125028203,
    "weight_decay": 0.01023916300437551,
    "num_workers": 4,
    "seed": 42,
}


def seed_everything(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==========================================
# 2. DATASET & DATALOADERS (NO AUGMENTATION)
# ==========================================

class OCTFolderDataset(Dataset):
    """Loads single-channel 2D OCT images from class subfolders (NOT_DME=0, DME=1)."""

    def __init__(self, split_dir, transform=None):
        self.split_dir = Path(split_dir)
        self.transform = transform
        self.class_to_idx = {"NOT_DME": 0, "DME": 1}
        self.samples = []

        valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
        for class_name, label in self.class_to_idx.items():
            class_dir = self.split_dir / class_name
            if not class_dir.exists():
                raise FileNotFoundError(f"Expected folder not found: {class_dir}")
            for file_path in sorted(class_dir.iterdir()):
                if file_path.suffix.lower() in valid_exts:
                    self.samples.append((file_path, label))

        if len(self.samples) == 0:
            raise RuntimeError(f"No valid images found in {self.split_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("L")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)

class ResizeAndPadWhite:
    """
    Resizes a grayscale PIL image so its longest side fits target_size
    while preserving aspect ratio, then pads the remaining borders with white (255).
    """

    def __init__(self, target_size=(224, 224), fill=255):
        self.target_h, self.target_w = target_size
        self.fill = fill

    def __call__(self, img):
        orig_w, orig_h = img.size  # PIL uses (Width, Height)

        # Compute uniform scale factor so neither dimension exceeds target
        scale = min(self.target_w / orig_w, self.target_h / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))

        img = img.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)

        # Calculate symmetric padding for left/top/right/bottom
        pad_w = self.target_w - new_w
        pad_h = self.target_h - new_h
        left = pad_w // 2
        top = pad_h // 2
        right = pad_w - left
        bottom = pad_h - top

        # ImageOps.expand takes (left, top, right, bottom)
        return ImageOps.expand(img, border=(left, top, right, bottom), fill=self.fill)
    
def get_base_transform(img_size):
    """Deterministic aspect-ratio-preserving resize with white padding."""
    return transforms.Compose([
        ResizeAndPadWhite(target_size=img_size, fill=255),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


def build_dataloaders(cfg):
    tfms = get_base_transform(cfg["img_size"])
    persist = cfg["num_workers"] > 0

    train_ds = OCTFolderDataset(os.path.join(cfg["data_dir"], "train"), transform=tfms)
    val_ds   = OCTFolderDataset(os.path.join(cfg["data_dir"], "val"),   transform=tfms)
    test_ds  = OCTFolderDataset(os.path.join(cfg["data_dir"], "test"),  transform=tfms)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        pin_memory=True,
        persistent_workers=persist,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
        persistent_workers=persist,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
        persistent_workers=persist,
    )

    print(f"Loaded Primary Dataset -> Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    return train_loader, val_loader, test_loader


def build_external_loader(external_dir, cfg):
    """Builds a DataLoader for an external test dataset organized as NOT_DME/ and DME/."""
    tfms = get_base_transform(cfg["img_size"])
    ext_ds = OCTFolderDataset(external_dir, transform=tfms)
    ext_loader = DataLoader(
        ext_ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
        persistent_workers=(cfg["num_workers"] > 0),
    )
    print(f"Loaded External Test Dataset -> {len(ext_ds)} images from '{external_dir}'")
    return ext_loader


# ==========================================
# 3. LIGHTWEIGHT MODEL WITH scSE ATTENTION
# ==========================================
class SpatialChannelSE(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        reduced = max(1, channels // reduction)
        self.cSE = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, reduced, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.sSE = nn.Sequential(
            nn.Conv2d(channels, 1, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.cSE(x) + x * self.sSE(x)


class DepthwiseSeparableSCSEBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, reduction=8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            SpatialChannelSE(out_ch, reduction=reduction),
        )

    def forward(self, x):
        return self.block(x)


class DMEOCTNet(nn.Module):
    def __init__(self, num_classes=2, in_channels=1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
        )
        self.stage1 = DepthwiseSeparableSCSEBlock(16, 32, stride=2, reduction=4)
        self.stage2 = DepthwiseSeparableSCSEBlock(32, 64, stride=2, reduction=8)
        self.stage3 = DepthwiseSeparableSCSEBlock(64, 128, stride=2, reduction=16)
        self.stage4 = DepthwiseSeparableSCSEBlock(128, 128, stride=2, reduction=16)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = torch.flatten(self.pool(x), 1)
        return self.classifier(x)


# ==========================================
# 4. TRAINING & EVALUATION ENGINE
# ==========================================
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, accum_steps):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    optimizer.zero_grad()

    for step, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(images)
            loss = criterion(logits, labels) / accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        running_loss += loss.item() * accum_steps * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_targets = []
    all_preds = []
    all_probs = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, targets)

        probs = torch.softmax(logits, dim=1)[:, 1]  # Probability of DME (class 1)
        preds = torch.argmax(logits, dim=1)

        total_loss += loss.item() * images.size(0)
        all_targets.append(targets.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_probs = np.concatenate(all_probs)

    avg_loss = total_loss / len(y_true)
    acc = (y_pred == y_true).mean()

    return avg_loss, acc, y_true, y_pred, y_probs


# ==========================================
# 5. GRAD-CAM VISUALIZATION
# ==========================================
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self.fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self.bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_inp, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, input_tensor, target_class=1):
        self.model.eval()
        self.model.zero_grad()

        logits = self.model(input_tensor)
        pred_class = int(logits.argmax(dim=1).item())
        if target_class is None:
            target_class = pred_class

        score = logits[0, target_class]
        score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)

        cam = torch.nn.functional.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False,
        )
        cam = cam.squeeze().cpu().numpy()

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam, pred_class, torch.softmax(logits, dim=1)[0, 1].item()

    def remove_hooks(self):
        self.fwd_hook.remove()
        self.bwd_hook.remove()


def save_gradcam_samples(model, dataset, device, out_dir, dataset_tag, num_per_class=6):
    gradcam_dir = os.path.join(out_dir, f"gradcam_{dataset_tag}")
    os.makedirs(gradcam_dir, exist_ok=True)

    cam_extractor = GradCAM(model, target_layer=model.stage4)
    class_names = {0: "NORMAL", 1: "DME"}

    indices_by_class = {0: [], 1: []}
    for idx, (_, label) in enumerate(dataset.samples):
        indices_by_class[label].append(idx)

    selected_indices = []
    for label in [0, 1]:
        selected_indices.extend(indices_by_class[label][:num_per_class])

    for idx in selected_indices:
        img_tensor, true_label_tensor = dataset[idx]
        true_label = int(true_label_tensor.item())
        img_path, _ = dataset.samples[idx]

        input_batch = img_tensor.unsqueeze(0).to(device)
        heatmap, pred_label, dme_prob = cam_extractor.generate(input_batch, target_class=1)

        orig_gray = np.clip(img_tensor.squeeze().numpy() * 0.5 + 0.5, 0.0, 1.0)
        orig_rgb = np.stack([orig_gray] * 3, axis=-1)

        jet_rgb = cm.get_cmap("jet")(heatmap)[..., :3]
        overlay = np.clip(0.60 * orig_rgb + 0.40 * jet_rgb, 0.0, 1.0)

        fig, axes = plt.subplots(1, 2, figsize=(10, 5), dpi=200)
        axes[0].imshow(orig_gray, cmap="gray")
        axes[0].set_title(f"Original OCT ({img_path.name})")
        axes[0].axis("off")

        status = "CORRECT" if true_label == pred_label else "MISCLASSIFIED"
        axes[1].imshow(overlay)
        axes[1].set_title(
            f"Grad-CAM (DME Focus) | {status}\n"
            f"True: {class_names[true_label]} | Pred: {class_names[pred_label]} (P_DME={dme_prob:.2f})"
        )
        axes[1].axis("off")

        plt.tight_layout()
        save_name = f"{status.lower()}_true-{class_names[true_label]}_pred-{class_names[pred_label]}_{img_path.stem}.png"
        plt.savefig(os.path.join(gradcam_dir, save_name))
        plt.close(fig)

    cam_extractor.remove_hooks()
    print(f"Saved {len(selected_indices)} Grad-CAM images -> {gradcam_dir}")


# ==========================================
# 6. PLOTS & EVALUATION SUITE
# ==========================================
def save_training_curves(history, out_dir):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[0].set_title("Loss Over Epochs DME vs Non-DME")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train Accuracy", marker="o", markersize=3)
    axes[1].plot(epochs, history["val_acc"], label="Val Accuracy", marker="s", markersize=3)
    axes[1].set_title("Accuracy Over Epochs DME vs Non-DME")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    plot_path = os.path.join(out_dir, "learning_curves.png")
    plt.savefig(plot_path)
    plt.close(fig)
    print(f"Saved learning curves  -> {plot_path}")

def plot_roc_curves(results_dict, save_path):
    """
    Plots ROC curves and AUC scores for multiple evaluation sets on one figure.

    Args:
        results_dict: dict mapping dataset label -> (y_true, y_probs), e.g.:
            {
                "Internal Test Set": (y_true_int, y_probs_int),
                "External Test Set": (y_true_ext, y_probs_ext),
            }
        save_path: output file path (e.g., 'results/roc_auc_comparison.png')
    """
    plt.figure(figsize=(7.5, 6.5), dpi=300)

    colors = ["#2563EB", "#DC2626", "#059669", "#D97706"]
    for idx, (label, (y_true, y_probs)) in enumerate(results_dict.items()):
        fpr, tpr, _ = roc_curve(y_true, y_probs)
        roc_auc = auc(fpr, tpr)
        color = colors[idx % len(colors)]

        plt.plot(
            fpr,
            tpr,
            color=color,
            lw=2.2,
            label=f"{label} (AUC = {roc_auc:.4f})",
        )

    # Diagonal random-classifier reference line
    plt.plot([0, 1], [0, 1], color="#64748B", lw=1.3, linestyle="--", label="Random Chance (AUC = 0.5000)")

    plt.xlim([-0.01, 1.01])
    plt.ylim([-0.01, 1.03])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11, fontweight="bold")
    plt.ylabel("True Positive Rate (Sensitivity)", fontsize=11, fontweight="bold")
    plt.title("ROC-AUC Comparison: Internal vs. External OCT Datasets DME vs Non-DME", fontsize=12.5, fontweight="bold")
    plt.legend(loc="lower right", frameon=True, fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved ROC-AUC plot -> {save_path}")


def run_evaluation_suite(model, loader, criterion, device, out_dir, dataset_tag, history=None):
    """
    Runs full evaluation on any dataset (internal test or external test),
    saves Confusion Matrix PNG, JSON/TXT metrics, and Grad-CAM overlays.
    """
    loss, acc, y_true, y_pred, y_prob = evaluate(model, loader, criterion, device)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    auc_score = float(roc_auc_score(y_true, y_prob))
    report_str = classification_report(y_true, y_pred, target_names=["NON-DME", "DME"], digits=4)

    metrics = {
        "dataset": dataset_tag,
        "loss": round(float(loss), 4),
        "accuracy": round(float(acc), 4),
        "roc_auc": round(auc_score, 4),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    print("\n" + "=" * 55)
    print(f"EVALUATION REPORT: {dataset_tag.upper()}")
    print("=" * 55)
    print(f"Accuracy         : {acc:.4f} | ROC-AUC: {auc_score:.4f}")
    print(f"Sensitivity (TPR): {sensitivity:.4f} | Specificity (TNR): {specificity:.4f}\n")
    print(report_str)

    # Save Confusion Matrix PNG
    fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=300)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-DME", "DME"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"DME vs Non-DME Confusion Matrix ({dataset_tag})")
    plt.tight_layout()
    cm_path = os.path.join(out_dir, f"confusion_matrix_{dataset_tag}.png")
    plt.savefig(cm_path)
    plt.close(fig)

    # Save TXT and JSON reports
    txt_path = os.path.join(out_dir, f"report_{dataset_tag}.txt")
    with open(txt_path, "w") as f:
        f.write(f"DME OCT Evaluation Report ({dataset_tag})\n")
        f.write("=" * 50 + "\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
        f.write("\nClassification Report:\n")
        f.write(report_str)

    json_path = os.path.join(out_dir, f"metrics_{dataset_tag}.json")
    payload = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": metrics,
    }
    if history is not None:
        payload["epoch_history"] = history
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved confusion matrix -> {cm_path}")
    print(f"Saved metrics reports  -> {txt_path} & {json_path}")

    # Generate Grad-CAM overlays
    save_gradcam_samples(model, loader.dataset, device, out_dir, dataset_tag, num_per_class=6)


# ==========================================
# 7. MAIN EXECUTION
# ==========================================
def main():
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    seed_everything(CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader = build_dataloaders(CONFIG)

    model = DMEOCTNet(num_classes=2, in_channels=1).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG["epochs"], eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())

    for epoch in range(1, CONFIG["epochs"] + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, CONFIG["accum_steps"]
        )
        val_loss, val_acc, _, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(round(float(train_loss), 6))
        history["val_loss"].append(round(float(val_loss), 6))
        history["train_acc"].append(round(float(train_acc), 6))
        history["val_acc"].append(round(float(val_acc), 6))

        saved_flag = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, CONFIG["save_path"])
            saved_flag = " [Saved Best]"

        print(
            f"Epoch {epoch:02d}/{CONFIG['epochs']:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}{saved_flag}"
        )

    save_training_curves(history, CONFIG["output_dir"])

    # Load best checkpoint before evaluating
    model.load_state_dict(torch.load(CONFIG["save_path"], map_location=device, weights_only=True))
    
    # 1. Evaluate on primary internal test set
    run_evaluation_suite(
        model, test_loader, criterion, device, CONFIG["output_dir"],
        dataset_tag="internal_test", history=history
    )

    # 2. Evaluate on external dataset (if configured and folder exists)
    ext_dir = CONFIG.get("external_test_dir")
    if ext_dir and os.path.exists(ext_dir):
        ext_loader = build_external_loader(ext_dir, CONFIG)
        run_evaluation_suite(
            model, ext_loader, criterion, device, CONFIG["output_dir"],
            dataset_tag="external_test"
        )
    elif ext_dir:
        print(f"\nSkipping external evaluation: '{ext_dir}' not found.")

    roc_inputs = {}

    # 1. Internal Test Set
    int_loss, int_acc, y_true_int, y_pred_int, y_probs_int = evaluate(
        model, test_loader, criterion, device
    )
    roc_inputs["Internal Test Set"] = (y_true_int, y_probs_int)

    # 2. External Test Set (if configured/available)
    if ext_loader is not None:
        ext_loss, ext_acc, y_true_ext, y_pred_ext, y_probs_ext = evaluate(
            model, ext_loader, criterion, device
        )
        roc_inputs["External Test Set"] = (y_true_ext, y_probs_ext)

    # 3. Display & Save Combined ROC-AUC Graph
    roc_save_path = os.path.join(CONFIG["output_dir"], "roc_auc_internal_vs_external.png")
    plot_roc_curves(roc_inputs, save_path=roc_save_path)


if __name__ == "__main__":
    main()