import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import argparse

def load_and_preprocess_image(image_path):
    """Load and preprocess image for prediction"""
    img = Image.open(image_path)
    img = img.resize((32, 32))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict_image(model_path, image_path):
    """Predict class of input image"""
    # Load model
    model = tf.keras.models.load_model(model_path)
    
    # Class names
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    # Load and preprocess image
    img_array = load_and_preprocess_image(image_path)
    
    # Make prediction
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions[0])
    confidence = np.max(predictions[0])
    
    # Display results
    plt.figure(figsize=(8, 6))
    img = Image.open(image_path)
    plt.imshow(img)
    plt.title(f'Predicted: {class_names[predicted_class]} (Confidence: {confidence:.2f})')
    plt.axis('off')
    plt.show()
    
    print(f'Predicted class: {class_names[predicted_class]}')
    print(f'Confidence: {confidence:.4f}')
    
    return class_names[predicted_class], confidence

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Predict image class using trained CNN model')
    parser.add_argument('--image', required=True, help='Path to image file')
    parser.add_argument('--model', default='cifar10_cnn_model.h5', help='Path to trained model')
    
    args = parser.parse_args()
    
    predict_image(args.model, args.image)
