import os
import torch
from torchvision import transforms
import timm
from PIL import Image
import random


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"The script is running on {device}")

model = timm.create_model('deit_small_distilled_patch16_224.fb_in1k', pretrained=True)
model.to(device)
model.eval()

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])

test_dir = "sampled_images"
image_files = [os.path.join(test_dir, f) for f in os.listdir(test_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

if len(image_files) < 1000:
    raise ValueError(f"Found only {len(image_files)} images in {test_dir}, but 1000 are required.")

sampled_files = random.sample(image_files, 1000)

predictions = {}
for img_path in sampled_files:
    try:
        img = Image.open(img_path).convert("RGB")
    except Exception as e:
        print(f"Skipping {img_path} due to error: {e}")
        continue

    input_tensor = preprocess(img)
    input_batch = input_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_batch)
    _, predicted_idx = torch.max(output, 1)
    predictions[img_path] = predicted_idx.item()

output_file = "output_deit_small_distilled.csv"
with open(output_file, "w") as f:
    for img_path, pred in predictions.items():
        f.write(f"{img_path},{pred}\n")
print(f"deit_small_distilled: Saved predictions for {len(predictions)} images to {output_file}")