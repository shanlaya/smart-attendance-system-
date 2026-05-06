import cv2 
import os
import numpy as np

dataset_path = "dataset"

# Create recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
ids = []

print("Reading dataset images...")

for image_name in os.listdir(dataset_path):

    # Only process images starting with User
    if not image_name.startswith("user"):
        continue

    image_path = os.path.join(dataset_path, image_name)

    # Read image in grayscale
    gray_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if gray_img is None:
        continue

    # Extract ID safely
    parts = image_name.split(".")
    if len(parts) < 3:
        continue

    try:
        id = int(parts[1])
    except:
        continue

    faces.append(gray_img)
    ids.append(id)

print("Training model...")

recognizer.train(faces, np.array(ids))

# Create trainer folder if not exists
if not os.path.exists("trainer"):
    os.makedirs("trainer")

# Save trained model
recognizer.save("trainer/trainer.yml")

print("Training completed successfully")