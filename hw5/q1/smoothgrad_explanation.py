import torch
import torchvision.models as models
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from PIL import Image
import json


def get_gradient(image, predicted_idx):
    x = image.clone().detach().requires_grad_(True)
    output = model(normalize(x).unsqueeze(0))
    gradient = torch.autograd.grad(output[0, predicted_idx], x)[0]
    return gradient.detach()


def smoothgrad(image, predicted_idx, num_samples, noise_level):
    gradients = torch.zeros_like(image)
    for _ in range(num_samples):
        noise = torch.randn_like(image) * noise_level
        noisy_image = (image + noise).clamp(0, 1)
        gradients += get_gradient(noisy_image, predicted_idx)
    return gradients / num_samples


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model = model.to(device)
model.eval()

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor()
])

normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

with open("imagenet_class_index.json") as f:
    class_idx = json.load(f)
labels = ["mountain_bike", "mousetrap", "paintbrush", "peacock", "piggy_bank"]
num_samples = 50
noise_level = 0.15

for label in labels:
    image = Image.open(f"imagenet_samples/{label}/{label}.JPEG").convert("RGB")
    image = preprocess(image).to(device)

    with torch.no_grad():
        output = model(normalize(image).unsqueeze(0))
        predicted_idx = output.argmax(dim=1).item()

    predicted_label = class_idx[str(predicted_idx)][1]
    torch.manual_seed(42)
    plain = get_gradient(image, predicted_idx)
    smooth = smoothgrad(image, predicted_idx, num_samples, noise_level)
    plain_map = plain.abs().mean(dim=0).cpu().numpy()
    smooth_map = smooth.abs().mean(dim=0).cpu().numpy()
    np.save(f"results/sg_{label}.npy", smooth_map)

    print("Actual label:", label)
    print("Predicted label:", predicted_label)
    print()

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(image.cpu().permute(1, 2, 0))
    plt.title(f"Original: {label}")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(plain_map, cmap="hot")
    plt.title("Plain Gradient")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(smooth_map, cmap="hot")
    plt.title(f"SmoothGrad: {predicted_label}")
    plt.axis("off")

    plt.tight_layout()
    plt.show()