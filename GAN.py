# ---------------------------
# 1. Imports and Setup
# ---------------------------
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset, TensorDataset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ----------------------------------
# 2. Dataset (MNIST example)
# ------------------------------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)

# Select a minority class to augment (e.g., digit '1')
minority_class = 1
minority_indices = [i for i, (_, label) in enumerate(train_dataset) if label == minority_class]
minority_dataset = torch.utils.data.Subset(train_dataset, minority_indices)

batch_size = 64
dataloader = DataLoader(minority_dataset, batch_size=batch_size, shuffle=True)

# ---------------------------
# 3. GAN Architecture
# ---------------------------
latent_dim = 100
img_size = 28*28

# Generator
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, img_size),
            nn.Tanh()
        )
        
    def forward(self, z):
        img = self.model(z)
        img = img.view(z.size(0), 1, 28, 28)
        return img

# Discriminator
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(img_size, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
        
    def forward(self, img):
        img_flat = img.view(img.size(0), -1)
        validity = self.model(img_flat)
        return validity

# Initialize models
G = Generator().to(device)
D = Discriminator().to(device)

criterion = nn.BCELoss()
optimizer_G = optim.Adam(G.parameters(), lr=0.0002)
optimizer_D = optim.Adam(D.parameters(), lr=0.0002)

# ---------------------------
# 4. Training GAN
# ---------------------------
epochs = 50

for epoch in range(epochs):
    for i, (imgs, _) in enumerate(dataloader):
        imgs = imgs.to(device)
        batch_size = imgs.size(0)
        
        # Labels
        real = torch.ones(batch_size, 1, device=device)
        fake = torch.zeros(batch_size, 1, device=device)
        
        # ---------------------
        # Train Discriminator
        # ---------------------
        optimizer_D.zero_grad()
        real_loss = criterion(D(imgs), real)
        z = torch.randn(batch_size, latent_dim, device=device)
        fake_imgs = G(z)
        fake_loss = criterion(D(fake_imgs.detach()), fake)
        d_loss = (real_loss + fake_loss) / 2
        d_loss.backward()
        optimizer_D.step()
        
        # -----------------
        # Train Generator
        # -----------------
        optimizer_G.zero_grad()
        g_loss = criterion(D(fake_imgs), real)
        g_loss.backward()
        optimizer_G.step()
    
    print(f"[Epoch {epoch+1}/{epochs}] D_loss: {d_loss.item():.4f} G_loss: {g_loss.item():.4f}")

# ---------------------------
# 5. Generate Synthetic Images
# ---------------------------
G.eval()
n_samples = 100
z = torch.randn(n_samples, latent_dim, device=device)
synthetic_imgs = G(z).detach().cpu()

# Visualize 10 generated images
fig, axes = plt.subplots(1, 10, figsize=(15,2))
for i in range(10):
    axes[i].imshow(synthetic_imgs[i].squeeze(), cmap='gray')
    axes[i].axis('off')
plt.show()

# ---------------------------
# 6. Prepare Augmented Dataset
# ---------------------------
# Convert MNIST train_dataset to TensorDataset (fixes TypeError)
all_imgs = []
all_labels = []

for img, label in train_dataset:
    all_imgs.append(img)
    all_labels.append(label)

all_imgs = torch.stack(all_imgs)
all_labels = torch.tensor(all_labels, dtype=torch.long)

train_dataset_tensor = TensorDataset(all_imgs, all_labels)

# Convert synthetic labels to same dtype
labels = torch.full((n_samples,), minority_class, dtype=torch.long)
augmented_dataset = TensorDataset(synthetic_imgs, labels)

# Combine original + synthetic
full_train_dataset = ConcatDataset([train_dataset_tensor, augmented_dataset])
train_loader = DataLoader(full_train_dataset, batch_size=64, shuffle=True)

# ---------------------------
# 7. Train a Classifier (CNN)
# ---------------------------
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(32*7*7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
        
    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

classifier = SimpleCNN().to(device)
optimizer_cls = optim.Adam(classifier.parameters(), lr=0.001)
criterion_cls = nn.CrossEntropyLoss()

# Training loop for classifier
epochs_cls = 5
for epoch in range(epochs_cls):
    classifier.train()
    total_loss = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer_cls.zero_grad()
        outputs = classifier(imgs)
        loss = criterion_cls(outputs, labels)
        loss.backward()
        optimizer_cls.step()
        total_loss += loss.item()
    print(f"[Classifier Epoch {epoch+1}/{epochs_cls}] Loss: {total_loss/len(train_loader):.4f}")

# ---------------------------
# 8. Evaluate Classifier on MNIST Test Set
# ---------------------------
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

classifier.eval()
correct = 0
total = 0
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = classifier(imgs)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"Test Accuracy: {100 * correct / total:.2f}%")
