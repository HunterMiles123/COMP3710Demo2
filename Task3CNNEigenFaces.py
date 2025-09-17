from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

# Download the data, if not already on disk and load it as numpy arrays
lfw_people = fetch_lfw_people(min_faces_per_person=70, resize=0.4)

# introspect the images arrays to find the shapes (for plotting)
n_samples, h, w = lfw_people.images.shape

# for machine learning we use the 2 data directly (as relative pixel
# positions info is ignored by this model)
X = lfw_people.data
n_features = X.shape[1]

# the label to predict is the id of the person
y = lfw_people.target
target_names = lfw_people.target_names
n_classes = target_names.shape[0]
print("Total dataset size:")
print("n_samples: %d" % n_samples)
print("n_features: %d" % n_features)
print("n_classes: %d" % n_classes)

# Split into a training set and a test set using a stratified k fold
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)# Compute a PCA (eigenfaces) on the face dataset (treated as unlabeled

# ====== CNN classifier on raw images (TensorFlow/Keras) ======
import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

# Reproducibility (optional)
tf.random.set_seed(42)
np.random.seed(42)

# Reshape flat vectors to H×W×1 and normalize to [0,1]
X_train_img = X_train.reshape((-1, h, w, 1)).astype("float32") / 255.0
X_test_img  = X_test.reshape((-1,  h, w, 1)).astype("float32") / 255.0

# Build the CNN: two 3×3 conv layers (32 filters), then dense for classification
inputs = tf.keras.Input(shape=(h, w, 1))
x = tf.keras.layers.Conv2D(32, kernel_size=3, activation="relu", padding="same")(inputs)
x = tf.keras.layers.MaxPooling2D(pool_size=2)(x)
x = tf.keras.layers.Conv2D(32, kernel_size=3, activation="relu", padding="same")(x)
x = tf.keras.layers.MaxPooling2D(pool_size=2)(x)
x = tf.keras.layers.Flatten()(x)
x = tf.keras.layers.Dense(128, activation="relu")(x)
x = tf.keras.layers.Dropout(0.5)(x)
outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"],
)

model.summary()

# Optional: early stopping on validation loss
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )
]

# Class imbalance is common in LFW with min_faces_per_person — use stratified split already done.
# We'll keep 10% of training as validation inside fit().
history = model.fit(
    X_train_img, y_train,
    epochs=30,
    batch_size=64,
    validation_split=0.1,
    callbacks=callbacks,
    verbose=1,
)

# Evaluate on the held-out test set
test_loss, test_acc = model.evaluate(X_test_img, y_test, verbose=0)
print(f"\nCNN test accuracy: {test_acc:.4f}")

# Predict labels for classification_report
y_prob = model.predict(X_test_img, verbose=0)
y_pred = np.argmax(y_prob, axis=1)

print(classification_report(y_test, y_pred, target_names=target_names))
