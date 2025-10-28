import tensorflow as tf

print("TensorFlow version:", tf.__version__)
print("GPU Available:", tf.config.list_physical_devices('GPU'))
print("Built with CUDA:", tf.test.is_built_with_cuda())

if tf.config.list_physical_devices('GPU'):
    print("GPU will be used for training!")
else:
    print("Only CPU will be used.")
