import os
import torch
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, Subset
import timm
from transformers import AutoModelForImageClassification
import argparse

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"The script is running on {device}")

parser = argparse.ArgumentParser(description="Run inference on CIFAR-10 test set")
parser.add_argument('model_name', type=str, help='Name of the fine-tuned model')
args = parser.parse_args()
model_name = args.model_name

if model_name == "vit-small-patch16-224":
    model = AutoModelForImageClassification.from_pretrained("WinKawaks/vit-small-patch16-224", num_labels=10, ignore_mismatched_sizes=True)
else:
    model = timm.create_model(model_name, pretrained=True, num_classes=10)
model.load_state_dict(torch.load(f'{model_name}_cifar10_final.pth'))
model.to(device)
model.eval()

preprocess = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

test_dataset = datasets.CIFAR10(root='data', train=False, download=True, transform=preprocess)

indices = list(range(1000))
test_subset = Subset(test_dataset, indices)
test_loader = DataLoader(test_subset, batch_size=1, shuffle=False)

predictions = {}
true_labels = {}
with torch.no_grad():
    for i, (inputs, labels) in enumerate(test_loader):
        inputs, labels = inputs.to(device), labels.to(device)
        output = model(inputs)
        if model_name == "vit-small-patch16-224":
            logits = output.logits
        else:
            logits = output
        _, predicted_idx = torch.max(logits, 1)
        predictions[i] = predicted_idx.item()
        true_labels[i] = labels.item()

correct = sum(1 for idx in predictions if predictions[idx] == true_labels[idx])
accuracy = correct / len(predictions)
print(f"{model_name}: Accuracy on 1000 test images: {accuracy:.4f}")

output_file = f"output_{model_name}.csv"
with open(output_file, "w") as f:
    f.write("index,prediction,true_label\n")
    for idx in predictions:
        f.write(f"{idx},{predictions[idx]},{true_labels[idx]}\n")
print(f"{model_name}: Saved predictions for {len(predictions)} images to {output_file}")
