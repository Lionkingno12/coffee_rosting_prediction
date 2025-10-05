import tensorflow as tf
import numpy as np
from keras.models import Sequential
from keras.layers import Dense
from keras.losses import BinaryCrossentropy
model=Sequential(
    tf.keras.Input(shape=(2,)),
    Dense(units=3,activation="sigmoid"),
    Dense(units=1,activation="sigmoid")
)
x_axis=np.array([[200,17],[200,14],[200,21],[200,22]])
y_axis=np.array([1,0,0,0])
model.compile(optimizer='adam',loss=BinaryCrossentropy())
model.fit(x_axis,y_axis,epochs=100)
test=np.array[[190,21]]
model.predict(test)