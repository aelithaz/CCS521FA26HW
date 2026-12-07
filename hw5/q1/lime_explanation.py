import torch
import torchvision.models as models
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
from PIL import Image
from skimage.segmentation import slic, mark_boundaries
from sklearn.metrics.pairwise import cosine_distances
from sklearn.linear_model import Ridge
import json


def perturb_image(image, segments, perturbation):
    perturbed = image.copy()
    for i in range(len(perturbation)):
        if perturbation[i] == 0:
            perturbed[segments == i] = 0
    return perturbed


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model = model.to(device)
model.eval()

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224)
])

normalize = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

with open("imagenet_class_index.json") as f:
    class_idx = json.load(f)
labels = ["mountain_bike", "mousetrap", "paintbrush", "peacock", "piggy_bank"]
num_samples = 1000
batch_size = 32
kernel_width = 0.25

for label in labels:
    image = Image.open(f"imagenet_samples/{label}/{label}.JPEG").convert("RGB")
    image = np.array(preprocess(image)) / 255.0
    segments = slic(image, n_segments=50, compactness=10, start_label=0)
    num_superpixels = len(np.unique(segments))

    np.random.seed(42)
    perturbations = np.random.randint(0, 2, size=(num_samples, num_superpixels))
    perturbations[0] = 1

    predictions = []
    with torch.no_grad():
        for start in range(0, num_samples, batch_size):
            batch = []
            for p in perturbations[start:start + batch_size]:
                perturbed = perturb_image(image, segments, p)
                tensor = normalize(perturbed.astype(np.float32))
                batch.append(tensor)
            batch = torch.stack(batch).to(device)
            output = model(batch)
            probabilities = torch.softmax(output, dim=1)
            predictions.extend(probabilities.cpu().numpy())

    predictions = np.array(predictions)
    predicted_idx = np.argmax(predictions[0])
    predicted_label = class_idx[str(predicted_idx)][1]
    scores = predictions[:, predicted_idx]
    distances = cosine_distances(perturbations, perturbations[0:1]).ravel()
    weights = np.exp(-(distances ** 2) / (kernel_width ** 2))

    surrogate = Ridge(alpha=1.0)
    surrogate.fit(perturbations, scores, sample_weight=weights)
    coefficients = surrogate.coef_
    np.savez(f"results/lime_{label}.npz", segments=segments, coefficients=coefficients)

    print("Actual label:", label)
    print("Predicted label:", predicted_label)
    print("Number of superpixels:", num_superpixels)
    print("Confidence:", scores[0])
    print()

    top_segments = np.argsort(coefficients)[-5:]
    top_segments = top_segments[coefficients[top_segments] > 0]
    mask = np.isin(segments, top_segments)

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title(f"Original: {label}")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    highlighted = image.copy()
    highlighted[~mask] *= 0.25
    plt.imshow(mark_boundaries(highlighted, mask.astype(int)))
    plt.title(f"LIME: {predicted_label}")
    plt.axis("off")

    plt.tight_layout()
    plt.show()