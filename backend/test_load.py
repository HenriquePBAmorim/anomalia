import tensorflow as tf

class SafeDense(tf.keras.layers.Dense):
    def __init__(self, **kwargs):
        if 'quantization_config' in kwargs:
            kwargs.pop('quantization_config')
        super().__init__(**kwargs)

print("Tensorflow version:", tf.__version__)

try:
    model = tf.keras.models.load_model(
        "../models/autoencoder.keras",
        custom_objects={'Dense': SafeDense}
    )
    print("Model loaded successfully with SafeDense!")
except Exception as e:
    print(f"Failed to load: {e}")
