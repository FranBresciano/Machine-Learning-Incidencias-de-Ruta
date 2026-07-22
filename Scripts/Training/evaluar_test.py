"""
Evalúa un checkpoint guardado contra el conjunto de TEST fijo (867 imágenes,
nunca usado en entrenamiento ni en early stopping).

Uso:
    python evaluar_test.py --modelo efficientnet_v2_s --checkpoint best_model_iter2.pth --img_size 384 --num_classes 26 --out iter2_test_results.json
    python evaluar_test.py --modelo efficientnet_b0    --checkpoint best_model_iter1.pth --img_size 224 --num_classes 31 --out iter1_test_results.json
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

BASE         = Path(r"X:\CarpetaWindows\ORT\Tesis\ML\Fotos")
TEST_DIR     = BASE / "test"
MODEL_PATH   = Path(r"X:\CarpetaWindows\ORT\Tesis\ML\models")
RESULTS_PATH = Path(r"X:\CarpetaWindows\ORT\Tesis\ML\Results")

BATCH_SIZE = 32

MODELOS_DISPONIBLES = {
    "efficientnet_b0":   (models.efficientnet_b0, None),
    "efficientnet_v2_s": (models.efficientnet_v2_s, None),
}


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", required=True, choices=list(MODELOS_DISPONIBLES.keys()))
    parser.add_argument("--checkpoint", required=True, help="Nombre del archivo .pth dentro de models/")
    parser.add_argument("--img_size", type=int, required=True)
    parser.add_argument("--num_classes", type=int, default=31, help="Cantidad de clases del modelo")
    parser.add_argument("--out", required=True, help="Nombre del .json de salida dentro de Results/")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only'}")

    test_transform = A.Compose([
        A.Resize(args.img_size, args.img_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    test_dataset = AlbumentationsDataset(TEST_DIR, transform=test_transform)
    test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    print(f"Test: {len(test_dataset)} imágenes, {len(test_dataset.classes)} clases")

    constructor_fn, _ = MODELOS_DISPONIBLES[args.modelo]
    model = constructor_fn(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, args.num_classes)

    checkpoint_path = MODEL_PATH / args.checkpoint
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    print(f"Checkpoint cargado: {checkpoint_path}")

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())

    test_acc = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    print(f"\nTest accuracy: {test_acc * 100:.2f}%")

    report = classification_report(
        all_labels, all_preds,
        target_names=test_dataset.classes,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(all_labels, all_preds)

    RESULTS_PATH.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_PATH / args.out
    with open(out_path, "w") as f:
        json.dump({
            "modelo": args.modelo,
            "checkpoint": args.checkpoint,
            "img_size": args.img_size,
            "num_classes": args.num_classes,
            "test_acc": test_acc,
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "clases": test_dataset.classes,
        }, f, indent=2)

    print(f"\nResultados guardados en {out_path}")


if __name__ == "__main__":
    main()