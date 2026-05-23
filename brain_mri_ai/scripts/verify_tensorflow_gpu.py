"""Verify TensorFlow GPU availability and print device details.

Run: python scripts/verify_tensorflow_gpu.py
"""
import tensorflow as tf

def main():
    print("TensorFlow version:", tf.__version__)
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        print("No GPU devices found. TensorFlow will run on CPU.")
    else:
        print(f"Found {len(gpus)} GPU(s):")
        for gpu in gpus:
            print("  -", gpu)
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logical_gpus = tf.config.list_logical_devices('GPU')
            print(f"Logical GPUs: {len(logical_gpus)}")
        except Exception as e:
            print("Could not set memory growth:", e)

if __name__ == '__main__':
    main()
