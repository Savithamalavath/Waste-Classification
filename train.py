import os
import tensorflow as trf 
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense,GlobalAveragePooling2D,BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping 


train=("D:\\venv\\Demo-covid19\\ml_source\\Waste Classification\\DATASET\\TRAIN")
test=("D:\\venv\\Demo-covid19\\ml_source\\Waste Classification\\DATASET\\TEST")

train_gen=ImageDataGenerator(
    rescale=1./255,
    rotation_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

test_gen=ImageDataGenerator(
    rescale=1./255,
    rotation_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)

train_data=train_gen.flow_from_directory(
    train,
    target_size=(224,224),
    batch_size=32,
    class_mode="categorical"
)

test_data=test_gen.flow_from_directory(
    test,
    target_size=(224,224),
    batch_size=32,
    class_mode="categorical"
)

bmodel = MobileNetV2(weights="imagenet", input_shape=(224, 224, 3), include_top=False)
bmodel.trainable=False

