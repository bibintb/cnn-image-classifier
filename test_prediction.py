import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load the trained model
model = tf.keras.models.load_model('cifar10_cnn_model.h5')

# Load CIFAR-10 test data
(_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
x_test = x_test.astype('float32') / 255.0

# Class names
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

# Test on a few random images
for i in range(3):
    idx = np.random.randint(0, len(x_test))
    img = x_test[idx]
    true_label = class_names[y_test[idx][0]]
    
    # Make prediction
    prediction = model.predict(np.expand_dims(img, axis=0))
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction)
    
    print(f"Image {i+1}: True={true_label}, Predicted={predicted_class}, Confidence={confidence:.3f}")

print(f"\nGPU Available: {len(tf.config.list_physical_devices('GPU')) > 0}")
print("Model loaded and predictions working!")
