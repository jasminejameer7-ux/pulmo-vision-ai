"""Train and evaluate the PULMO-VISION educational CNN on a labelled image folder."""
from pathlib import Path
import hashlib, json, random
import numpy as np
from PIL import Image, UnidentifiedImageError
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "dataset"
OUT = ROOT / "artifacts"
IMG_SIZE = (224, 224)
SEED = 42
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_files():
    classes = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())
    if len(classes) < 2:
        raise SystemExit("Create at least two class folders inside dataset/, each containing labelled sample images.")
    paths, labels, hashes = [], [], set()
    skipped = {"duplicate": 0, "unreadable": 0}
    for label, name in enumerate(classes):
        for path in sorted((DATA_DIR / name).rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTS:
                continue
            try:
                with Image.open(path) as im:
                    im.verify()
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest in hashes:
                    skipped["duplicate"] += 1
                    continue
                hashes.add(digest)
                paths.append(str(path)); labels.append(label)
            except (OSError, UnidentifiedImageError, ValueError):
                skipped["unreadable"] += 1
    y = np.asarray(labels, dtype=np.int32)
    counts = np.bincount(y, minlength=len(classes))
    if len(paths) < 20 or np.min(counts) < 5:
        raise SystemExit(f"Not enough valid images. Need at least 5 per class and 20 overall. Counts: {dict(zip(classes, counts.tolist()))}")
    print("Classes:", dict(zip(classes, counts.tolist())))
    print("Skipped:", skipped)
    return np.asarray(paths), y, classes


def _read_with_pillow(path_bytes):
    path = path_bytes.decode("utf-8")
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def load_image(path, label):
    image = tf.numpy_function(_read_with_pillow, [path], Tout=tf.uint8)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def make_dataset(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(32).prefetch(tf.data.AUTOTUNE)


def build_model(num_classes):
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="pulmo_vision_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    random.seed(SEED); np.random.seed(SEED); tf.random.set_seed(SEED)
    if not DATA_DIR.exists():
        raise SystemExit("Missing dataset/ folder. Read README.md for the required folder layout.")
    paths, labels, classes = collect_files()
    # Stratified image-level split. If patient identifiers exist, replace this with patient-level splitting to prevent leakage.
    p_train, p_temp, y_train, y_temp = train_test_split(paths, labels, test_size=0.30, random_state=SEED, stratify=labels)
    p_val, p_test, y_val, y_test = train_test_split(p_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp)
    print(f"Split: train={len(p_train)}, validation={len(p_val)}, test={len(p_test)}")
    train_ds = make_dataset(p_train, y_train, training=True)
    val_ds = make_dataset(p_val, y_val)
    test_ds = make_dataset(p_test, y_test)
    model = build_model(len(classes))
    OUT.mkdir(exist_ok=True)
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True), tf.keras.callbacks.ModelCheckpoint(OUT / "best_checkpoint.keras", monitor="val_loss", save_best_only=True)]
    history = model.fit(train_ds, validation_data=val_ds, epochs=30, callbacks=callbacks)
    model = tf.keras.models.load_model(OUT / "best_checkpoint.keras")
    probs = model.predict(test_ds, verbose=0)
    pred = np.argmax(probs, axis=1)
    acc = accuracy_score(y_test, pred)
    precision = precision_score(y_test, pred, average="macro", zero_division=0)
    recall = recall_score(y_test, pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, pred, labels=np.arange(len(classes)))
    model.save(OUT / "pulmo_cnn.keras")
    (OUT / "class_names.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
    metrics = {"accuracy": float(acc), "precision_macro": float(precision), "recall_macro": float(recall), "f1_macro": float(f1), "test_samples": int(len(y_test)), "class_names": classes, "split": {"train": int(len(y_train)), "validation": int(len(y_val)), "test": int(len(y_test))}, "note": "Measured on this dataset's held-out test split; not clinical validation."}
    (OUT / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savetxt(OUT / "confusion_matrix.csv", cm, delimiter=",", fmt="%d")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label"); ax.set_title("Held-out test confusion matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]): ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrix.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history.history.get("accuracy", []), label="Training accuracy")
    ax.plot(history.history.get("val_accuracy", []), label="Validation accuracy")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy"); ax.legend(); ax.set_title("Training history")
    fig.tight_layout(); fig.savefig(OUT / "training_history.png", dpi=160); plt.close(fig)
    (OUT / "classification_report.txt").write_text(classification_report(y_test, pred, target_names=classes, zero_division=0), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("Saved trained model and evaluation outputs in artifacts/.")

if __name__ == "__main__":
    main()
