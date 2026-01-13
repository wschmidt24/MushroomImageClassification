import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
import gc
import os

# Force CPU usage to avoid GPU memory issues
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'


def create_model(num_classes, img_size, learning_rate=0.001, l2_lambda=0.001):
    """
    Creates a MobileNetV2-based classifier with custom top layers, L2 regularization, and dropout.
    """
    # Clear any existing models/layers from memory
    tf.keras.backend.clear_session()
    gc.collect()

    try:
        # Input layer
        inputs = layers.Input(shape=(img_size, img_size, 3))

        # Normalize
        x = layers.Rescaling(1.0 / 255)(inputs)

        # Resize for MobileNetV2 (expects at least 32x32)
        x = layers.Resizing(128, 128)(x)

        # MobileNetV2 preprocessing
        x = layers.Lambda(
            lambda x: tf.keras.applications.mobilenet_v2.preprocess_input(
                tf.cast(x, tf.float32)
            )
        )(x)

        # Load pre-trained MobileNetV2 (without top)
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=(128, 128, 3),
            include_top=False,
            weights='imagenet',
        )

        # Freeze base model
        base_model.trainable = False

        # Connect base model
        x = base_model(x)

        # Custom top layers
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dense(
            128,
            activation='relu',
            kernel_regularizer=regularizers.L2(l2_lambda)
        )(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(
            64,
            activation='relu',
            kernel_regularizer=regularizers.L2(l2_lambda)
        )(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(num_classes, activation='softmax')(x)

        # Create model
        model = tf.keras.Model(
            inputs=inputs,
            outputs=outputs,
            name='mobilenetv2_classifier'
        )

        # Compile model
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    except Exception as e:
        print(f"Error in create_model: {str(e)}")
        raise


def unfreeze_model(model, num_layers_to_unfreeze=20):
    """
    Unfreeze the last `num_layers_to_unfreeze` layers of the base MobileNetV2 model for fine-tuning.
    """
    try:
        # Clear memory
        gc.collect()

        # Locate the base model inside the full model
        base_model = None
        for layer in model.layers:
            if isinstance(layer, tf.keras.Model):
                base_model = layer
                break

        if base_model is None:
            raise ValueError("Could not find base model layer")

        # Enable fine-tuning
        base_model.trainable = True

        # Freeze all layers except the last `num_layers_to_unfreeze`
        for layer in base_model.layers[:-num_layers_to_unfreeze]:
            layer.trainable = False

        # Print summary of unfrozen layers
        print("\nTrainable layers after unfreezing:")
        for layer in base_model.layers[-num_layers_to_unfreeze:]:
            print(f"Unfrozen layer: {layer.name}")
        print(f"\nTotal number of unfrozen layers: {num_layers_to_unfreeze}")

        # Recompile with reduced learning rate for fine-tuning
        optimizer = tf.keras.optimizers.Adam(learning_rate=5e-6)
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    except Exception as e:
        print(f"Error in unfreeze_model: {str(e)}")
        raise
