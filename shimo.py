import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_class_weight

# Load Dataset
IMG_SIZE = 128
DATA_DIR = "datasets"

raw_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=None,
    shuffle=True,
    seed=42
)

class_names = raw_ds.class_names
print("Classes:", class_names)

images = []
labels = []

for img, label in raw_ds:
    images.append(img.numpy())
    labels.append(label.numpy())

images = np.array(images)
labels = np.array(labels)

train_images, val_images, train_labels, val_labels = train_test_split(
    images, labels, test_size=0.2, random_state=42, stratify=labels
)

# Explore the Data (4 shapes: train_images, train_labels, val_images, val_labels)
print("train_images shape:", train_images.shape)
print("train_labels shape:", train_labels.shape)
print("val_images shape:", val_images.shape)
print("val_labels shape:", val_labels.shape)

# Class Weights to balance unequal class counts
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_labels),
    y=train_labels
)
class_weights = dict(enumerate(weights))
print("Class weights:", class_weights)

# Preprocess
train_images = train_images.astype("float32") / 255.0
val_images = val_images.astype("float32") / 255.0

# Build CNN Model
l2_reg = regularizers.l2(1e-4)

model = models.Sequential([
    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.Conv2D(32, (3, 3), activation="relu", kernel_regularizer=l2_reg),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu", kernel_regularizer=l2_reg),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation="relu", kernel_regularizer=l2_reg),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation="relu", kernel_regularizer=l2_reg),
    layers.Dropout(0.5),
    layers.Dense(len(class_names), activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train
history = model.fit(
    train_images,
    train_labels,
    validation_data=(val_images, val_labels),
    epochs=12,
    batch_size=32,
    class_weight=class_weights
)

# Evaluate
val_loss, val_acc = model.evaluate(val_images, val_labels)
print("Validation Accuracy:", val_acc)

# Plot Accuracy & Loss
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.title("Accuracy over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.title("Loss over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig("training_curves.png")
plt.show()

# Confusion Matrix
val_probs = model.predict(val_images)
val_preds = np.argmax(val_probs, axis=1)

cm = confusion_matrix(val_labels, val_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap="Blues")
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()

# Sample Prediction on First Validation Image
sample_probs = model.predict(val_images[:1])
pred_idx = np.argmax(sample_probs[0])

print("Predicted:", class_names[pred_idx])
print("Actual:", class_names[val_labels[0]])

# Save Model
model.save("cnn_model-1.keras")
print("Saved model to cnn_model-1.keras")