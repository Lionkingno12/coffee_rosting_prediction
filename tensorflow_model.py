import tensorflow as tf
import numpy as np
from keras.models import Sequential
from keras.layers import Dense
model=Sequential(
    Dense(units=3,activation="sigmoid",name="layer 1"),
    Dense(units=1,activation="sigmoid",name="layer 2")
)
model.compile()
model.fit()
x_axis=np.array[[[200,17],[200,14],[200,21],[200,22]]]
y_axis=np.array[[1,0,0,0]]
test=np.array[[190,21]]
model.predict(test)