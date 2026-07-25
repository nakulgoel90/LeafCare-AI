import os
import numpy as np
from utils.preprocess import preprocess_image
dataset_path = "dataset"
label_map = {
    "Tomato_healthy": 0,
    "Tomato_Early_blight": 1,
    "Tomato_Late_blight": 2
}
images = []
labels = []

for folder_name in os.listdir(dataset_path):

    folder_path = os.path.join(dataset_path, folder_name)

    if os.path.isdir(folder_path):

        for image_name in os.listdir(folder_path):

            image_path = os.path.join(folder_path, image_name)

            image = preprocess_image(image_path)

            if image is not None and folder_name in label_map:
                images.append(image)
                labels.append(label_map[folder_name])

images = np.array(images)
labels = np.array(labels)

print("Images Shape :", images.shape)
print("Labels Shape :", labels.shape)

print("Total Images :", len(images))
print("Total Labels :", len(labels))

print("\nDataset Loaded Successfully!")