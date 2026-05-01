import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

# Simulated dataset (replace later if needed)
X = np.random.rand(4000, 63)   # 21 landmarks * 3
y = np.random.randint(0, 26, 4000)

y = to_categorical(y, 26)

model = Sequential([
    Dense(128, activation='relu', input_shape=(63,)),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(26, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.fit(X, y, epochs=15, batch_size=64)

model.save("isl_model.h5")

print("Model trained and saved!")