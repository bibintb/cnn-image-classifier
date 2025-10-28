import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load model and test data
model = tf.keras.models.load_model('cifar10_cnn_model.h5')
(_, _), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
x_test = x_test.astype('float32') / 255.0

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

# Demo predictions
print("🚀 CNN Image Classification Demo")
print("=" * 40)

for i in range(5):
    idx = np.random.randint(0, len(x_test))
    img = x_test[idx]
    true_label = class_names[y_test[idx][0]]
    
    prediction = model.predict(np.expand_dims(img, axis=0), verbose=0)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction)
    
    status = "✅" if predicted_class == true_label else "❌"
    print(f"{status} True: {true_label:>10} | Predicted: {predicted_class:>10} | Confidence: {confidence:.1%}")

print("\n🎯 GPU Status:", "Enabled" if tf.config.list_physical_devices('GPU') else "Disabled")
