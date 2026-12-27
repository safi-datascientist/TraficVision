"""
Convert the Keras model to TensorFlow Lite so the server does not need
TensorFlow at all (TensorFlow alone uses most of a 500 MB container).

Run this ONCE on your own computer, from the project folder, with the
virtual environment that has TensorFlow installed:

    python convert_to_tflite.py

Reads : saved_models/1/resnet50_model.keras
Writes: saved_models/1/resnet50_model.tflite

Options:
    --images FOLDER   also compare Keras vs TFLite on real images in FOLDER
                      (e.g. a few GTSRB test images)
    --float16         shrink the file to ~half size (tiny accuracy change).
                      Default is full float32, which matches Keras exactly.
"""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input


BASE_DIR = Path(__file__).resolve().parent
KERAS_PATH = BASE_DIR / "saved_models" / "1" / "resnet50_model.keras"
TFLITE_PATH = BASE_DIR / "saved_models" / "1" / "resnet50_model.tflite"

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def load_keras_model():

    print(f"[1/4] Loading Keras model: {KERAS_PATH}")

    if not KERAS_PATH.exists():
        raise SystemExit(f"Model file not found: {KERAS_PATH}")

    try:
        return tf.keras.models.load_model(
            KERAS_PATH,
            custom_objects={"preprocess_input": preprocess_input},
            compile=False
        )

    except ValueError as e:

        # Only needed if the Lambda layer was saved in a way Keras refuses
        # to load by default. This is your own model file, so it is fine.
        if "safe_mode" not in str(e):
            raise

        print("      (retrying with safe_mode=False for the Lambda layer)")

        return tf.keras.models.load_model(
            KERAS_PATH,
            custom_objects={"preprocess_input": preprocess_input},
            compile=False,
            safe_mode=False
        )


def convert(model, use_float16):

    print("[2/4] Converting to TFLite...")

    converter = None
    export_dir = tempfile.mkdtemp(prefix="saved_model_")

    try:

        # Keras 3: export() writes a clean inference SavedModel.
        if hasattr(model, "export"):
            model.export(export_dir)
        else:
            tf.saved_model.save(model, export_dir)

        converter = tf.lite.TFLiteConverter.from_saved_model(export_dir)

    except Exception as e:

        print(f"      SavedModel route failed ({type(e).__name__}: {e})")
        print("      Trying direct conversion from the Keras model...")

        converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if use_float16:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]

    try:
        tflite_bytes = converter.convert()
    finally:
        shutil.rmtree(export_dir, ignore_errors=True)

    TFLITE_PATH.write_bytes(tflite_bytes)

    print(
        f"      Saved: {TFLITE_PATH} "
        f"({TFLITE_PATH.stat().st_size / (1024 ** 2):.1f} MB)"
    )


def load_test_images(folder, height, width, limit=20):

    images = []

    if folder is None:
        return images

    paths = sorted(
        p for p in Path(folder).iterdir()
        if p.suffix.lower() in IMAGE_SUFFIXES
    )[:limit]

    for path in paths:

        with Image.open(path) as im:

            if im.mode in ("RGBA", "LA", "P"):
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, rgba)

            im = im.convert("RGB").resize((width, height))

            images.append(np.asarray(im, dtype=np.float32))

    return images


def verify(model, images_folder, use_float16):

    print("[3/4] Checking TFLite output against Keras...")

    height = model.input_shape[1]
    width = model.input_shape[2]

    try:
        # Same runtime the server will use (preferred if installed)
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        Interpreter = tf.lite.Interpreter

    interpreter = Interpreter(model_path=str(TFLITE_PATH))
    interpreter.allocate_tensors()

    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    print(f"      TFLite input : {input_detail['shape']} {input_detail['dtype'].__name__}")
    print(f"      TFLite output: {output_detail['shape']}")

    rng = np.random.default_rng(0)

    samples = [
        rng.integers(0, 256, size=(height, width, 3)).astype(np.float32)
        for _ in range(6)
    ]

    real_images = load_test_images(images_folder, height, width)

    samples += real_images

    max_diff = 0.0
    same_class = 0

    for sample in samples:

        batch = sample[np.newaxis, ...]

        keras_out = np.asarray(model.predict(batch, verbose=0))[0]

        interpreter.set_tensor(input_detail["index"], batch)
        interpreter.invoke()
        tflite_out = interpreter.get_tensor(output_detail["index"])[0]

        max_diff = max(max_diff, float(np.max(np.abs(keras_out - tflite_out))))

        same_class += int(np.argmax(keras_out) == np.argmax(tflite_out))

    print(
        f"      Compared {len(samples)} images "
        f"({len(real_images)} real, {len(samples) - len(real_images)} random)"
    )
    print(f"      Same predicted class : {same_class}/{len(samples)}")
    print(f"      Largest probability difference: {max_diff:.6f}")

    limit = 0.02 if use_float16 else 0.001

    if same_class == len(samples) and max_diff <= limit:
        print("      RESULT: PASS - TFLite matches the Keras model.")
    else:
        print("      RESULT: CHECK - outputs differ more than expected.")
        print("      Do not deploy yet; send this output to Claude.")


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default=None)
    parser.add_argument("--float16", action="store_true")
    args = parser.parse_args()

    model = load_keras_model()

    print(f"      Input shape : {model.input_shape}")
    print(f"      Output shape: {model.output_shape}")

    convert(model, args.float16)

    verify(model, args.images, args.float16)

    print("[4/4] Done.")
    print("      Next: use the new main.py, then redeploy.")


if __name__ == "__main__":
    main()