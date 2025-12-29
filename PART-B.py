

!pip install segmentation-models-pytorch opencv-python

!mkdir -p /content/images
!mv /content/*_HC.png /content/images/

!mkdir -p /content/masks
!mv /content/*_HC_Annotation.png /content/masks/

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt

IMAGE_DIR = "/content/images"
MASK_DIR  = "/content/masks"

print("Images:", len(os.listdir(IMAGE_DIR)))
print("Masks :", len(os.listdir(MASK_DIR)))

class FetalDataset(Dataset):
    def __init__(self, img_dir, mask_dir):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transforms.ToTensor()

        self.images = []
        for img in sorted(os.listdir(img_dir)):
            base, ext = os.path.splitext(img)
            mask_name = base + "_Annotation" + ext
            if os.path.exists(os.path.join(mask_dir, mask_name)):
                self.images.append(img)

        print(f"✅ Valid image-mask pairs: {len(self.images)}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        base, ext = os.path.splitext(img_name)

        img_path  = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, base + "_Annotation" + ext)

        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask  = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        image = cv2.resize(image, (256, 256))
        mask  = cv2.resize(mask, (256, 256))

        image = self.transform(image)
        mask  = torch.tensor(mask / 255.0).unsqueeze(0).float()

        return image, mask

train_dataset = FetalDataset(IMAGE_DIR, MASK_DIR)

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=2
)

img, mask = train_dataset[0]
print(img.shape, mask.shape)

device = "cuda" if torch.cuda.is_available() else "cpu"

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=1,
    classes=1
).to(device)

class DiceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits, targets, smooth=1):
        probs = torch.sigmoid(logits)
        probs = probs.view(-1)
        targets = targets.view(-1)

        intersection = (probs * targets).sum()
        dice = (2. * intersection + smooth) / (
            probs.sum() + targets.sum() + smooth
        )
        return 1 - dice


bce = nn.BCEWithLogitsLoss()
dice = DiceLoss()

def loss_fn(pred, gt):
    return dice(pred, gt) + bce(pred, gt)


optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

def train_model(model, loader, epochs=40):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for img, mask in loader:
            img, mask = img.to(device), mask.to(device)

            optimizer.zero_grad()
            pred = model(img)
            loss = loss_fn(pred, mask)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}]  Loss: {total_loss/len(loader):.4f}")

train_model(model, train_loader, epochs=60)

def process_image(image_path, model):
    model.eval()

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (256,256))
    tensor = transforms.ToTensor()(img).unsqueeze(0).to(device)

    with torch.no_grad():
        pred = torch.sigmoid(model(tensor))[0,0].cpu().numpy()

    th = np.percentile(pred, 92)
    mask = (pred > th).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)

    contours = [c for c in contours if cv2.contourArea(c) > 500]

    if len(contours) == 0:
        raise ValueError("❌ Skull not detected. Check mask quality.")

    cnt = max(contours, key=cv2.contourArea)

    ellipse = cv2.fitEllipse(cnt)
    (cx, cy), (w, h), angle = ellipse

    A = (int(cx), int(cy - h/2))
    C = (int(cx), int(cy + h/2))
    B = (int(cx - w/2), int(cy))
    D = (int(cx + w/2), int(cy))

    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    cv2.ellipse(out, ellipse, (0,0,255), 2)
    cv2.line(out, A, C, (0,255,0), 2)
    cv2.line(out, B, D, (255,255,0), 2)

    for p,l in zip([A,B,C,D],['A','B','C','D']):
        cv2.circle(out, p, 5, (255,0,0), -1)
        cv2.putText(out, l, (p[0]+5,p[1]-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255,255,255), 2)

    return out

img, _ = train_dataset[0]
img = img.unsqueeze(0).to(device)

with torch.no_grad():
    pred = torch.sigmoid(model(img))[0,0].cpu().numpy()

plt.imshow(pred, cmap="gray")
plt.title("Skull Probability Map")
plt.axis("off")
plt.show()

test_image = os.path.join(IMAGE_DIR, os.listdir(IMAGE_DIR)[0])
result = process_image(test_image, model)

plt.figure(figsize=(6,6))
plt.imshow(result)
plt.axis("off")
plt.show()