import tensorflow as tf
from tensorflow.keras import layers, models

# -----------------------------
# Load Dataset
# -----------------------------
train_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset",
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(224, 224),
    batch_size=32
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset",
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(224, 224),
    batch_size=32
)

# -----------------------------
# Show Class Names
# -----------------------------
print("\nClasses:")
print(train_dataset.class_names)

# -----------------------------
# Improve Performance
# -----------------------------
AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.prefetch(buffer_size=AUTOTUNE)

# -----------------------------
# Build CNN Model
# -----------------------------
model = models.Sequential([

    layers.Input(shape=(224, 224, 3)),

    # Normalize Images
    layers.Rescaling(1./255),

    # First Convolution Block
    layers.Conv2D(32, (3,3), activation="relu"),
    layers.MaxPooling2D(),

    # Second Convolution Block
    layers.Conv2D(64, (3,3), activation="relu"),
    layers.MaxPooling2D(),

    # Third Convolution Block
    layers.Conv2D(128, (3,3), activation="relu"),
    layers.MaxPooling2D(),

    # Flatten
    layers.Flatten(),

    # Dense Layer
    layers.Dense(128, activation="relu"),

    # Output Layer (3 Classes)
    layers.Dense(3, activation="softmax")

])

# -----------------------------
# Compile Model
# -----------------------------
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# -----------------------------
# Model Summary
# -----------------------------
model.summary()

# -----------------------------
# Train Model
# -----------------------------
history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=10
)

# -----------------------------
# Save Model
# -----------------------------
model.save("models/leaf_disease_model.keras")

print("\nModel Saved Successfully!")

# -----------------------------
# Final Accuracy
# -----------------------------
print("\nTraining Accuracy :", history.history["accuracy"][-1])
print("Validation Accuracy :", history.history["val_accuracy"][-1])

