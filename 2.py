

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, Flatten, Input, Conv2D, MaxPooling2D
from tensorflow.keras.optimizers import Adam, RMSprop,Nadam,Adadelta,Adagrad,SGD,Adamax
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
import pandas as pd
import tensorflow as tf


OUTPUT_FOLDER = 'D:/Results/'
DATASET_PATH = 'D:/RetinalImages/'
def create_alexnet(input_shape, num_classes):
    input_layer = Input(shape=input_shape)
    x = Conv2D(96, (11,11), strides=(4,4), activation='relu')(input_layer)
    x = MaxPooling2D((3,3), strides=(2,2))(x)
    x = Conv2D(256, (5,5), padding='same', activation='relu')(x)
    x = Conv2D(256, (5,5), padding='same', activation='relu')(x)
    x = MaxPooling2D((3,3), strides=(2,2))(x)
    x = Conv2D(384, (3,3), padding='same', activation='relu')(x)
    x = Conv2D(384, (3,3), padding='same', activation='relu')(x)
    x = Conv2D(256, (3,3), padding='same', activation='relu')(x)
    x = MaxPooling2D((3,3), strides=(2,2))(x)
    x = Flatten()(x)
    x = Dense(4096, activation='relu')(x)
    x = Dropout(0.5)(x)
    x = Dense(4096, activation='relu')(x)
    x = Dropout(0.5)(x)
    output_layer = Dense(num_classes, activation='softmax')(x)
    return Model(inputs=input_layer, outputs=output_layer)
def get_data_generators(path):
    datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

    train_gen = datagen.flow_from_directory(
        path, target_size=(227,227),
        class_mode='categorical', subset='training',
        batch_size=32, shuffle=True)

    val_gen = datagen.flow_from_directory(
        path, target_size=(227,227),
        class_mode='categorical', subset='validation',
        batch_size=32, shuffle=True)

    return train_gen, val_gen

train_gen, val_gen = get_data_generators(DATASET_PATH)
num_classes = train_gen.num_classes
class_labels = {v:k for k,v in train_gen.class_indices.items()}
def get_severity(label):
    severity_map = {
        "healthy": "No DR",
        "mild": "Mild",
        "moderate": "Moderate",
        "severe": "Severe",
        "proliferative": "Very Severe"
    }
    return severity_map.get(label.lower(), "Unknown")

results = {}
for opt_name, opt in [('Adam', Adam(learning_rate=3e-4)),('RMSprop', RMSprop(learning_rate=3e-4))]:
    model = create_alexnet((227,227,3), num_classes)
    model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])

  #  reduce_lr = ReduceLROnPlateau(monitor='val_loss', patience=3, factor=0.5)
   # early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    early_stop = EarlyStopping(monitor='val_loss',    patience=25,    restore_best_weights=True,    verbose=1   )

    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3,min_lr=1e-7,verbose=1)

    print(f"Training with {opt_name}...")
    model.fit(train_gen, validation_data=val_gen, epochs=48,callbacks=[reduce_lr, early_stop])
    test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
        DATASET_PATH, target_size=(227,227),
        class_mode='categorical', shuffle=False, batch_size=32)

    y_true = test_gen.classes
    filenames = test_gen.filenames

    y_score = model.predict(test_gen)
    y_pred = np.argmax(y_score, axis=1)
    data = []
    for i in range(len(filenames)):
        image_name = filenames[i]
        actual_label = class_labels[y_true[i]]
        predicted_label = class_labels[y_pred[i]]
        confidence = np.max(y_score[i])

        severity = get_severity(predicted_label)

        data.append([
            image_name,
            actual_label,
            predicted_label,
            severity,
            confidence
        ])

    df = pd.DataFrame(data, columns=[
        "Image Name",
        "Actual Class",
        "Predicted Class",
        "Severity Level",
        "Confidence Score"
    ])

    excel_path = os.path.join(OUTPUT_FOLDER, f"Predictions_{opt_name}.xlsx")
    df.to_excel(excel_path, index=False)

    print(f"Excel saved: {excel_path}")

    conf_mat = confusion_matrix(y_true, y_pred)

    TP = np.diag(conf_mat).sum()
    FP = conf_mat.sum(axis=0) - np.diag(conf_mat)
    FN = conf_mat.sum(axis=1) - np.diag(conf_mat)
    TN = conf_mat.sum() - (FP + FN + TP)

    acc = (TP + TN.sum()) / (TP + FP.sum() + FN.sum() + TN.sum())
    sensitivity = TP / (TP + FN.sum())
    specificity = TN.sum() / (TN.sum() + FP.sum())

    fpr, tpr, _ = roc_curve(y_true, y_score[:,1], pos_label=1)
    roc_auc = auc(fpr, tpr)
    
    with open(os.path.join(OUTPUT_FOLDER, f"metrics_{opt_name}.txt"), "w") as f:
     f.write(f"Accuracy: {acc:.4f}\n")
     f.write(f"Sensitivity: {sensitivity:.4f}\n")
     f.write(f"Specificity: {specificity:.4f}\n")
     f.write(f"AUC: {roc_auc:.4f}\n")
       
    plt.figure(figsize=(6,6))
    sns.heatmap(conf_mat, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {opt_name}")
    plt.savefig(os.path.join(OUTPUT_FOLDER, f"CM_{opt_name}.png"))
    plt.close()

