import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
import pandas as pd
import os
import shutil
from sklearn.model_selection import train_test_split
import numpy as np

def create_model(num_classes):
    # Load pre-trained ResNet50 model
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    
    # Freeze the base model layers
    base_model.trainable = False
    
    # Add custom classification layers
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(512, activation='relu')(x)
    x = Dropout(0.3)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    # Create the model
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Compile the model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    return model, base_model

def split_dataset(source_dir, train_dir, test_dir, test_size=0.3, random_state=42):
    """Split dataset into train and test sets"""
    # Create train and test directories if they don't exist
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)
    
    # Get all class directories
    class_dirs = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
    
    for class_dir in class_dirs:
        # Create class directories in train and test
        os.makedirs(os.path.join(train_dir, class_dir), exist_ok=True)
        os.makedirs(os.path.join(test_dir, class_dir), exist_ok=True)
        
        # Get all images in the class directory
        images = [f for f in os.listdir(os.path.join(source_dir, class_dir)) 
                 if f.lower().endswith('.bmp')]
        
        # Split images into train and test
        train_images, test_images = train_test_split(
            images, test_size=test_size, random_state=random_state
        )
        
        # Copy images to respective directories
        for img in train_images:
            src = os.path.join(source_dir, class_dir, img)
            dst = os.path.join(train_dir, class_dir, img)
            shutil.copy2(src, dst)
            
        for img in test_images:
            src = os.path.join(source_dir, class_dir, img)
            dst = os.path.join(test_dir, class_dir, img)
            shutil.copy2(src, dst)

def train_model():
    # Source directory containing all images
    source_dir = 'dataset'
    train_dir = 'dataset/train'
    test_dir = 'dataset/test'
    
    # Split dataset if not already split
    if not os.path.exists(train_dir) or not os.path.exists(test_dir):
        print("Splitting dataset into train and test sets...")
        split_dataset(source_dir, train_dir, test_dir)
    
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=0.2
    )
    
    # Only rescaling for validation and test
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Load training data
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(224, 224),
        batch_size=16,  # Reduced batch size for ResNet
        class_mode='categorical',
        subset='training'
    )
    
    # Load validation data
    validation_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(224, 224),
        batch_size=16,
        class_mode='categorical',
        subset='validation'
    )
    
    # Load test data
    test_generator = val_test_datagen.flow_from_directory(
        test_dir,
        target_size=(224, 224),
        batch_size=16,
        class_mode='categorical'
    )
    
    # Create and train model
    model, base_model = create_model(len(train_generator.class_indices))
    
    # Save class indices
    class_indices = train_generator.class_indices
    pd.DataFrame(list(class_indices.items()), columns=['class', 'index']).to_csv('class_indices.csv', index=False)
    
    # First phase: Train only the top layers
    print("Phase 1: Training top layers...")
    history1 = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // train_generator.batch_size,
        epochs=20,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // validation_generator.batch_size,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=3,
                restore_best_weights=True
            )
        ]
    )
    
    # Second phase: Fine-tune the ResNet layers
    print("Phase 2: Fine-tuning ResNet layers...")
    base_model.trainable = True
    
    # Recompile the model with a lower learning rate
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    history2 = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // train_generator.batch_size,
        epochs=30,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // validation_generator.batch_size,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True
            ),
            tf.keras.callbacks.ModelCheckpoint(
                'cervical_cancer_model.h5',
                monitor='val_accuracy',
                save_best_only=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=3,
                min_lr=1e-7
            )
        ]
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_loss, test_accuracy, test_precision, test_recall = model.evaluate(test_generator)
    print(f"\nTest Results:")
    print(f"Accuracy: {test_accuracy:.4f}")
    print(f"Precision: {test_precision:.4f}")
    print(f"Recall: {test_recall:.4f}")
    
    # Save the final model
    model.save('cervical_cancer_model.h5')
    print("Model training completed and saved!")

if __name__ == "__main__":
    train_model() 