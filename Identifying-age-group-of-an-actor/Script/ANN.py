# Importing necessary libraries
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, InputLayer
from tensorflow.keras.utils import to_categorical
import imageio.v2 as imageio
from PIL import Image

# Reading the data
train = pd.read_csv(r'E:\\Mohnish Devaraj\\Infosys Intern\\Projects\\Identifying age group of an actor\\Data\\train.csv')
test = pd.read_csv(r'E:\\Mohnish Devaraj\\Infosys Intern\\Projects\\Identifying age group of an actor\\Data\\test.csv')

np.random.seed(10)
idx = np.random.choice(train.index)
img_name = train.ID[idx]
img = imageio.imread(os.path.join('E:\\Mohnish Devaraj\\Infosys Intern\\Projects\\Identifying age group of an actor\\Data\\Train', img_name))
print('Age group:', train.Class[idx])
plt.imshow(img)
plt.axis('off')
plt.show()

temp = []
for img_name in train.ID:
    img_path = os.path.join('E:\\Mohnish Devaraj\\Infosys Intern\\Projects\\Identifying age group of an actor\\Data\\Train', img_name)
    img = imageio.imread(img_path)
    img = np.array(Image.fromarray(img).resize((32, 32))).astype('float32')    
    temp.append(img)
train_x = np.stack(temp)

temp = []
for img_name in test.ID:
    img_path = os.path.join('E:\\Mohnish Devaraj\\Infosys Intern\\Projects\\Identifying age group of an actor\\Data\\Test', img_name)
    img = imageio.imread(img_path)
    img = np.array(Image.fromarray(img).resize((32, 32))).astype('float32')    
    temp.append(img)
test_x = np.stack(temp)

# Normalizing the images
train_x = train_x / 255.
test_x = test_x / 255.

# Encoding the categorical variable to numeric
lb = LabelEncoder()
train_y = lb.fit_transform(train.Class)
train_y = to_categorical(train_y)

# Specifying all the parameters we will be using in our network
input_num_units = (32, 32, 3)
hidden_num_units = 500
output_num_units = 3
epochs = 5
batch_size = 128

model = Sequential([
  InputLayer(input_shape=input_num_units),
  Flatten(),
  Dense(units=hidden_num_units, activation='relu'),
  Dense(units=output_num_units, activation='softmax'),
])

# Printing model summary
model.summary()

# Compiling and Training Network
model.compile(optimizer='sgd', loss='categorical_crossentropy', metrics=['accuracy'])

model.fit(train_x, train_y, batch_size=batch_size, epochs=epochs, verbose=1)

# Training model along with validation data
model.fit(train_x, train_y, batch_size=batch_size, epochs=epochs, verbose=1, validation_split=0.2)

# Predicting and importing the result in a csv file
pred = np.argmax(model.predict(test_x), axis=1)
pred = lb.inverse_transform(pred)
test['Class'] = pred
test.to_csv('out.csv', index=False)

# Visual Inspection of predictions
idx = 2481
img_name = test.ID[idx]
img_path = os.path.join(
    'E:\\Mohnish Devaraj\\Infosys Intern\\Projects\\Identifying age group of an actor\\Data\\Test',
    img_name
)
img = imageio.imread(img_path)
plt.imshow(np.array(Image.fromarray(img).resize((128, 128))))
plt.axis('off')
pred = np.argmax(model.predict(test_x), axis=1)
pred_label = lb.inverse_transform([pred[idx]])[0]
print('Predicted Age Group:', pred_label)



