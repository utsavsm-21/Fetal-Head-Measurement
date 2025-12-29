

import os

EXCEL_PATH = "/content/landmarks.xlsx.csv"
IMAGE_DIR = "/content/images"

if not os.path.exists(IMAGE_DIR):
    raise FileNotFoundError(f"Images folder not found: {IMAGE_DIR}")

print("Number of files in folder:", len(os.listdir(IMAGE_DIR)))
print("Sample files:", os.listdir(IMAGE_DIR)[:10])

!mkdir -p /content/images
!mv /content/*_HC.png /content/images/

import pandas as pd
df = pd.read_csv(EXCEL_PATH)
df["image_name"] = df["image_name"].str.strip().str.lower()
print(df.head())


for f in os.listdir(IMAGE_DIR):
    old_path = os.path.join(IMAGE_DIR, f)
    new_path = os.path.join(IMAGE_DIR, f.lower())
    os.rename(old_path, new_path)

missing_files = [f for f in df["image_name"] if not os.path.exists(os.path.join(IMAGE_DIR, f))]
print("Missing images:", missing_files)


import torch
from torch.utils.data import Dataset
import cv2

class LandmarkDataset(Dataset):
    def __init__(self, df, image_dir, transform=None):
        self.df = df
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row["image_name"]
        img_path = os.path.join(self.image_dir, img_name)


        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        landmarks = torch.tensor(row[1:].values.astype(float), dtype=torch.float32)

        if self.transform:
            image = self.transform(image)

        return image, landmarks

from torch.utils.data import random_split

dataset = LandmarkDataset(df, IMAGE_DIR)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

print("Train samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))


from torch.utils.data import DataLoader

BATCH_SIZE = 8

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

for images, landmarks in train_loader:
    print("Batch image shape:", images[0].shape if isinstance(images, list) else images.shape)
    print("Batch landmarks shape:", landmarks.shape)
    break


import matplotlib.pyplot as plt

def visualize_prediction(idx):
    img, landmarks = dataset[idx]
    plt.imshow(img)
    if isinstance(landmarks, torch.Tensor):
        landmarks = landmarks.numpy().reshape(-1, 2)
    plt.scatter(landmarks[:,0], landmarks[:,1], c='r', s=20)
    plt.show()

visualize_prediction(0)