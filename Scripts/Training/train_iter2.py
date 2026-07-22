import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models
from torchvision.models import EfficientNet_V2_S_Weights
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from PIL import Image
from pathlib import Path
import json
import time
import copy

# ── Paths
BASE       = Path(r"X:\CarpetaWindows\ORT\Tesis\ML\Fotos")
TRAIN_DIR  = BASE / "train"
VAL_DIR    = BASE / "val"
TEST_DIR   = BASE / "test"
MODEL_PATH = Path(r"X:\CarpetaWindows\ORT\Tesis\ML\models")

# ── Hiperparámetros
IMG_SIZE    = 384
BATCH_SIZE  = 32
LR          = 1e-4
NUM_CLASSES = 26
PATIENCE    = 7

# ── Dataset
class AlbumentationsDataset(Dataset):
    def __init__(self, root, transform=None):
        self.dataset = datasets.ImageFolder(root)
        self.transform = transform
        self.classes = self.dataset.classes
        self.class_to_idx = self.dataset.class_to_idx

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        path, label = self.dataset.samples[idx]
        image = np.array(Image.open(path).convert("RGB"))
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented["image"]
        return image, label

# ── Funciones
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += images.size(0)
    return total_loss / total, 100. * correct / total

def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += images.size(0)
    return total_loss / total, 100. * correct / total

class EarlyStopping:
    def __init__(self, patience=7, min_delta=0.1):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best_acc  = 0
        self.best_weights = None

    def __call__(self, val_acc, model):
        if val_acc > self.best_acc + self.min_delta:
            self.best_acc = val_acc
            self.best_weights = copy.deepcopy(model.state_dict())
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'}")

    train_transform = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=30, p=0.7),
        A.GridDistortion(p=0.3),
        A.ElasticTransform(p=0.3),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.8),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    val_test_transform = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    train_dataset = AlbumentationsDataset(TRAIN_DIR, transform=train_transform)
    val_dataset   = AlbumentationsDataset(VAL_DIR,   transform=val_test_transform)
    test_dataset  = AlbumentationsDataset(TEST_DIR,  transform=val_test_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

    class_counts = np.array([len(list((TRAIN_DIR / c).iterdir())) for c in train_dataset.classes])
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * len(class_weights)
    class_weights_tensor = torch.FloatTensor(class_weights).to(device)

    model = models.efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)
    model = model.to(device)
    print(f"Parámetros entrenables: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    # ── FASE 1
    print("\n" + "=" * 60)
    print("FASE 1: Entrenando solo el classifier (backbone congelado)")
    print("=" * 60)

    optimizer  = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    early_stop = EarlyStopping(patience=5, min_delta=0.1)
    history    = {"fase1": {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []},
                  "fase2": {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}}

    print(f"\n{'Epoch':>6} {'Train Loss':>11} {'Train Acc':>10} {'Val Loss':>10} {'Val Acc':>9} {'Time':>6}")
    print("-" * 60)

    for epoch in range(1, 11):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc     = val_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        history["fase1"]["train_loss"].append(train_loss)
        history["fase1"]["train_acc"].append(train_acc)
        history["fase1"]["val_loss"].append(val_loss)
        history["fase1"]["val_acc"].append(val_acc)
        elapsed = time.time() - t0
        print(f"{epoch:>6} {train_loss:>11.4f} {train_acc:>9.2f}% {val_loss:>10.4f} {val_acc:>8.2f}% {elapsed:>5.1f}s")
        if val_acc > early_stop.best_acc:
            torch.save(model.state_dict(), MODEL_PATH / "checkpoint_fase1_iter2.pth")
        if early_stop(val_acc, model):
            print(f"\n⚡ Early stopping en epoch {epoch}")
            model.load_state_dict(early_stop.best_weights)
            break

    print(f"\nFase 1 completa. Mejor val_acc: {early_stop.best_acc:.2f}%")

    # ── FASE 2
    print("\n" + "=" * 60)
    print("FASE 2: Unfreezing últimas capas del backbone")
    print("=" * 60)

    for i, block in enumerate(model.features):
        if i >= len(model.features) - 3:
            for param in block.parameters():
                param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"Parámetros entrenables: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

    optimizer2  = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR * 0.1)
    scheduler2  = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer2, patience=3, factor=0.5)
    early_stop2 = EarlyStopping(patience=PATIENCE, min_delta=0.1)
    best_val_acc = early_stop.best_acc

    print(f"\n{'Epoch':>6} {'Train Loss':>11} {'Train Acc':>10} {'Val Loss':>10} {'Val Acc':>9} {'Time':>6}")
    print("-" * 60)

    for epoch in range(1, 31):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer2, device)
        val_loss, val_acc     = val_epoch(model, val_loader, criterion, device)
        scheduler2.step(val_loss)
        history["fase2"]["train_loss"].append(train_loss)
        history["fase2"]["train_acc"].append(train_acc)
        history["fase2"]["val_loss"].append(val_loss)
        history["fase2"]["val_acc"].append(val_acc)
        elapsed = time.time() - t0
        print(f"{epoch:>6} {train_loss:>11.4f} {train_acc:>9.2f}% {val_loss:>10.4f} {val_acc:>8.2f}% {elapsed:>5.1f}s")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH / "best_model_iter2.pth")
            print(f"         ✓ Mejor modelo guardado (val_acc={val_acc:.2f}%)")
        if early_stop2(val_acc, model):
            print(f"\n⚡ Early stopping en epoch {epoch}")
            model.load_state_dict(early_stop2.best_weights)
            break

    print(f"\nFase 2 completa. Mejor val_acc: {best_val_acc:.2f}%")

    with open(MODEL_PATH / "iter2_results.json", "w") as f:
        json.dump({"best_val_acc": best_val_acc, "history": history}, f, indent=2)
    print(f"\nResultados guardados en iter2_results.json")