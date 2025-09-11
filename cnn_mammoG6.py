import os, glob, textwrap, pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.metrics import AUC
from tensorflow.keras.callbacks import Callback, EarlyStopping
from tensorflow.keras import mixed_precision
import time
import json, datetime, uuid
import re
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import cv2
import os
os.environ['TF_GPU_ALLOCATOR'] = 'cuda_malloc_async'


# Pasta até Mammo_Bench  (observe a barra final)
BASE_DIR = r"E:/CNN/dataset/Mammo_Data/Mammo-Bench"
BASE_DIR = os.environ.get('MAMMO_PATH', BASE_DIR)   # permite override
# Caminho da pasta onde está o notebook + pasta outputs
EXPERIMENTO = "sexta_geracao"
SAVE_DIR = f"E:/CNN//outputs/{EXPERIMENTO}"
os.makedirs(SAVE_DIR, exist_ok=True)


# ---- sub-pastas úteis ----
CSV_DIR   = os.path.join(BASE_DIR, 'CSV_Files')
IMG_DIR   = os.path.join(BASE_DIR, 'Preprocessed_Dataset')
MASK_DIR  = os.path.join(BASE_DIR, 'Masks')

CSV_FILE = os.path.join(CSV_DIR, 'mammo-bench_nbm_classification.csv')

if not os.path.exists(CSV_FILE):
    raise FileNotFoundError(f"🚫 CSV não encontrado: {CSV_FILE}\nVerifique o nome e o caminho.")


print('CSV      :', CSV_DIR)
print('Images   :', IMG_DIR)
print('Masks    :', MASK_DIR)

# ===== CELULA DE SANITY-CHECK (opcional, pode comentar) =====
# if False:   # ← mude para True se precisar depurar
#     import glob, pandas as pd, textwrap, subprocess, sys
#     print('📂 Estrutura parcial:')
#     subprocess.run(['ls','-R', BASE_DIR], text=True, stdout=sys.stdout, stderr=sys.stderr, check=False)

#     csv_list = glob.glob(os.path.join(BASE_DIR, '**', '*nbm*csv'), recursive=True)
#     print('CSVs encontrados:', csv_list[:3], '...')
#     test_df = pd.read_csv(csv_list[0], nrows=1)
#     print(test_df.head())


# ================= 1. HIPERPARÂMETROS ===================
HP = dict(
    img_size       = 512,
    channels       = 1,
    num_classes    = 3,
    conv_blocks    = 6,
    filters_init   = 32,
    kernel_size    = 5,
    pool_size      = 2,
    dropout_rate   = 0.30,
    dense_units    = 512,
    lr             = 1e-4,
    batch_size     = 8,
    epochs         = 25
)

# ============== 2. LEITURA DO CSV + FILTRO ===============

label_col  = 'classification'
label_map = {
    'Normal': 0,
    'Benign': 1,
    'Malignant': 2
}
df = pd.read_csv(CSV_FILE, low_memory=False)
df = df[df[label_col].isin(label_map.keys())].reset_index(drop=True)

# Equaliza as classes com até 7000 exemplos cada
df_balanced = (
    df.groupby(label_col, group_keys=False)
      .apply(lambda x: x.sample(n=min(len(x), 7000), random_state=42))
      .reset_index(drop=True)
)
df_balanced = df_balanced[df_balanced[label_col].isin(label_map.keys())].copy()
df_balanced['label'] = df_balanced[label_col].map(label_map)
df_balanced['img_path'] = df_balanced['preprocessed_image_path'].apply(lambda p: os.path.join(BASE_DIR, p))

# df_balanced['img_path'] = BASE_DIR + '/' + df_balanced['raw_image_path']


# ⚠️ Remove arquivos com caminho corrompido ou inexistente
df_balanced = df_balanced[df_balanced['img_path'].apply(lambda p: os.path.exists(p))].reset_index(drop=True)

# Confirma classes válidas
df_balanced = df_balanced[df_balanced['label'].isin([0, 1, 2])].reset_index(drop=True)

train_df, val_df = train_test_split(
    df_balanced, test_size=0.15, stratify=df_balanced['label'], random_state=42
)

print('Distribuição final após balanceamento:')
print(df_balanced[label_col].value_counts())

print('\nDistribuição no conjunto de TREINO:')
print(train_df[label_col].value_counts())
print("\nDistribuição percentual no conjunto de TREINO:")
print((train_df[label_col].value_counts(normalize=True) * 100).round(2))

print('\nDistribuição no conjunto de VALIDAÇÃO:')
print(val_df[label_col].value_counts())
print("\nDistribuição percentual no conjunto de VALIDAÇÃO:")
print((val_df[label_col].value_counts(normalize=True) * 100).round(2))

# ================== 3. PIPELINE TF.DATA ===================
import tensorflow as tf

def decode_uint8(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=1)
    return img

def to_float_and_resize(img, label):
    img = tf.image.resize(img, [HP['img_size'], HP['img_size']])
    img = tf.image.convert_image_dtype(img, tf.float32)
    return img, label

def augment_image(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, max_delta=0.1)
    img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
    noise = tf.random.normal(shape=tf.shape(img), mean=0.0, stddev=0.02, dtype=tf.float32)
    img = tf.clip_by_value(img + noise, 0.0, 1.0)
    return img, label

def build_ds(table, training=True):
    paths = table['img_path'].values
    labels = table['label'].values
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training: ds = ds.shuffle(len(table))
    ds = ds.map(lambda p,l: (decode_uint8(p), l), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.map(to_float_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(HP['batch_size']).prefetch(tf.data.AUTOTUNE)


# GPU check
print("\n✅ GPU disponível:", tf.config.list_physical_devices('GPU'))
print("Se estiver vazia, o modelo usará apenas CPU.\n")

print("Linhas após filtro : 43425")
print("classification")
print("    Normal                  28896")
print("    Malignant                7244")
print("    Benign                   7050")
print("    Suspicious Malignant      235")
print("Name: count, dtype: int64")
print("✅  Datasets prontos — ainda sem chamar model.fit()")

# for img, label in train_ds.take(1):
#     print("Imagem:", img.shape)
#     print("Label :", label.numpy())
#     print("Label dtype:", label.dtype)

# =================== 5. ARQUITETURA CNN ====================
from tensorflow.keras import layers, models
from tensorflow.keras.metrics import AUC
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)
from tensorflow.keras import mixed_precision

def build_custom_cnn(hp=HP):
    inputs = layers.Input(shape=(hp['img_size'], hp['img_size'], hp['channels']))
    x = inputs
    filters = hp['filters_init']

    for _ in range(hp['conv_blocks']):
        x = layers.Conv2D(filters, hp['kernel_size'], padding='same', activation='swish')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(filters, hp['kernel_size'], padding='same', activation='swish')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPool2D(hp['pool_size'])(x)
        filters *= 2

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(hp['dense_units'], activation='relu')(x)
    x = layers.Dropout(hp['dropout_rate'])(x)
    outputs = layers.Dense(hp['num_classes'], activation='softmax')(x)

    model = models.Model(inputs, outputs)
    model.compile(
    optimizer=tf.keras.optimizers.Adam(HP['lr']),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']  # ✅ sem AUC agora
)

    return model

model = build_custom_cnn()
model.summary()

# ================ 6. TREINAMENTO COM CALLBACKS ===============


class TimeBasedCheckpoint(Callback):
    def __init__(self, save_path, interval_minutes=20):
        super().__init__()
        self.save_path = save_path
        self.interval = interval_minutes * 60
        self.last_save = time.time()

    def on_epoch_end(self, epoch, logs=None):
        now = time.time()
        if now - self.last_save >= self.interval:
            fname = self.save_path.format(epoch=epoch+1)
            self.model.save(fname)
            print(f'\n✅ Modelo salvo: {fname}')
            self.last_save = now

cb = [
    ModelCheckpoint(
        filepath=os.path.join(SAVE_DIR, 'cnn_checkpoint_ep{epoch:02d}.h5'),
        save_freq='epoch',
        save_weights_only=False,
        save_best_only=False,
        verbose=1
    ),
    EarlyStopping(
        monitor='val_auc',
        patience=5,
        restore_best_weights=True,
        mode='max'
    ),
    ReduceLROnPlateau(monitor="val_auc",
      factor=0.5,
      patience=2,
      mode="max",
      verbose=1
    )
]

# 🚀 INICIAR TREINAMENTO
# (Não use parâmetros nomeados como train_ds= ou val_ds=)


train_ds = build_ds(train_df, training=True)
val_ds   = build_ds(val_df,   training=False)


history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=HP["epochs"],
    callbacks=cb
)


run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
hist_path = os.path.join(SAVE_DIR, f"history_{run_id}.json")

with open(hist_path, "w") as fp:
    json.dump(history.history, fp)

print(f"✅ Histórico salvo em: {hist_path}")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open(os.path.join(SAVE_DIR, f"model_{run_id}.tflite"), "wb") as f:
    f.write(tflite_model)

# model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

# model.fit(x_train, y_train, batch_size=batch_size, epochs=epochs, validation_split=0.1)

print("\n✅ Treinamento finalizado.")

run_id = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M")
hist_path = os.path.join(SAVE_DIR, f"history_{run_id}.json")

with open(hist_path, 'w') as f:
    json.dump(history.history, f)

print(f"📁 Histórico salvo em: {hist_path}")


# Model: "model"
# _________________________________________________________________
#  Layer (type)                Output Shape              Param #
# =================================================================
#  input_1 (InputLayer)        [(None, 512, 512, 1)]     0

#  conv2d (Conv2D)             (None, 512, 512, 32)      832

#  batch_normalization (BatchN  (None, 512, 512, 32)     128
#  ormalization)

#  conv2d_1 (Conv2D)           (None, 512, 512, 32)      25632

#  batch_normalization_1 (Batc  (None, 512, 512, 32)     128
#  hNormalization)

#  max_pooling2d (MaxPooling2D  (None, 256, 256, 32)     0
#  )

#  conv2d_2 (Conv2D)           (None, 256, 256, 64)      51264

#  batch_normalization_2 (Batc  (None, 256, 256, 64)     256
#  hNormalization)

#  conv2d_3 (Conv2D)           (None, 256, 256, 64)      102464

#  batch_normalization_3 (Batc  (None, 256, 256, 64)     256
#  hNormalization)

#  max_pooling2d_1 (MaxPooling  (None, 128, 128, 64)     0
#  2D)

#  conv2d_4 (Conv2D)           (None, 128, 128, 128)     204928

#  batch_normalization_4 (Batc  (None, 128, 128, 128)    512
#  hNormalization)

#  conv2d_5 (Conv2D)           (None, 128, 128, 128)     409728

#  batch_normalization_5 (Batc  (None, 128, 128, 128)    512
#  hNormalization)

#  max_pooling2d_2 (MaxPooling  (None, 64, 64, 128)      0
#  2D)

#  conv2d_6 (Conv2D)           (None, 64, 64, 256)       819456

#  batch_normalization_6 (Batc  (None, 64, 64, 256)      1024
#  hNormalization)

#  conv2d_7 (Conv2D)           (None, 64, 64, 256)       1638656

#  batch_normalization_7 (Batc  (None, 64, 64, 256)      1024
#  hNormalization)

#  max_pooling2d_3 (MaxPooling  (None, 32, 32, 256)      0
#  2D)

#  conv2d_8 (Conv2D)           (None, 32, 32, 512)       3277312

#  batch_normalization_8 (Batc  (None, 32, 32, 512)      2048
#  hNormalization)

#  conv2d_9 (Conv2D)           (None, 32, 32, 512)       6554112

#  batch_normalization_9 (Batc  (None, 32, 32, 512)      2048
#  hNormalization)

#  max_pooling2d_4 (MaxPooling  (None, 16, 16, 512)      0
#  2D)

#  conv2d_10 (Conv2D)          (None, 16, 16, 1024)      13108224

#  batch_normalization_10 (Bat  (None, 16, 16, 1024)     4096
#  chNormalization)

#  conv2d_11 (Conv2D)          (None, 16, 16, 1024)      26215424

#  batch_normalization_11 (Bat  (None, 16, 16, 1024)     4096
#  chNormalization)

#  max_pooling2d_5 (MaxPooling  (None, 8, 8, 1024)       0
#  2D)

#  global_average_pooling2d (G  (None, 1024)             0
#  lobalAveragePooling2D)

#  dense (Dense)               (None, 512)               524800

#  dropout (Dropout)           (None, 512)               0

#  dense_1 (Dense)             (None, 3)                 1539

# =================================================================
# Total params: 52,950,499
# Trainable params: 52,942,435
# Non-trainable params: 8,064
# _________________________________________________________________
# Epoch 1/25
# 2025-05-18 18:23:31.678624: I tensorflow/stream_executor/cuda/cuda_dnn.cc:384] Loaded cuDNN version 8600
# 2025-05-18 18:23:33.506525: I tensorflow/stream_executor/cuda/cuda_blas.cc:1614] TensorFloat-32 will be used for the matrix multiplication. This will only be logged once.
# 2232/2232 [==============================] - ETA: 0s - loss: 1.0976 - accuracy: 0.3909   
# Epoch 1: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep01.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1926s 847ms/step - loss: 1.0976 - accuracy: 0.3909 - val_loss: 24.2326 - val_accuracy: 0.3333 - lr: 1.0000e-04
# Epoch 2/25
# 2232/2232 [==============================] - ETA: 0s - loss: 1.0222 - accuracy: 0.4417   
# Epoch 2: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep02.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1838s 823ms/step - loss: 1.0222 - accuracy: 0.4417 - val_loss: 12.5672 - val_accuracy: 0.3356 - lr: 1.0000e-04
# Epoch 3/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9977 - accuracy: 0.4567   
# Epoch 3: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep03.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1770s 793ms/step - loss: 0.9977 - accuracy: 0.4567 - val_loss: 22.6497 - val_accuracy: 0.3321 - lr: 1.0000e-04
# Epoch 4/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9903 - accuracy: 0.4678   
# Epoch 4: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep04.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1730s 775ms/step - loss: 0.9903 - accuracy: 0.4678 - val_loss: 3.8664 - val_accuracy: 0.3365 - lr: 1.0000e-04
# Epoch 5/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9789 - accuracy: 0.4670   
# Epoch 5: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep05.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1835s 822ms/step - loss: 0.9789 - accuracy: 0.4670 - val_loss: 5.5758 - val_accuracy: 0.3340 - lr: 1.0000e-04
# Epoch 6/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9703 - accuracy: 0.4718   
# Epoch 6: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep06.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1737s 778ms/step - loss: 0.9703 - accuracy: 0.4718 - val_loss: 59.6196 - val_accuracy: 0.2937 - lr: 1.0000e-04
# Epoch 7/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9643 - accuracy: 0.4723   
# Epoch 7: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep07.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1720s 771ms/step - loss: 0.9643 - accuracy: 0.4723 - val_loss: 3.0046 - val_accuracy: 0.3517 - lr: 1.0000e-04
# Epoch 8/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9582 - accuracy: 0.4856   
# Epoch 8: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep08.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1729s 775ms/step - loss: 0.9582 - accuracy: 0.4856 - val_loss: 8.0296 - val_accuracy: 0.3229 - lr: 1.0000e-04
# Epoch 9/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9520 - accuracy: 0.4830   
# Epoch 9: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep09.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1719s 770ms/step - loss: 0.9520 - accuracy: 0.4830 - val_loss: 389.2047 - val_accuracy: 0.3349 - lr: 1.0000e-04
# Epoch 10/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9458 - accuracy: 0.4857   
# Epoch 10: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep10.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1728s 774ms/step - loss: 0.9458 - accuracy: 0.4857 - val_loss: 183.3458 - val_accuracy: 0.3241 - lr: 1.0000e-04
# Epoch 11/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9474 - accuracy: 0.4844   
# Epoch 11: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep11.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1718s 770ms/step - loss: 0.9474 - accuracy: 0.4844 - val_loss: 72.3523 - val_accuracy: 0.3333 - lr: 1.0000e-04
# Epoch 12/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9426 - accuracy: 0.4894   
# Epoch 12: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep12.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1728s 774ms/step - loss: 0.9426 - accuracy: 0.4894 - val_loss: 209.1899 - val_accuracy: 0.3333 - lr: 1.0000e-04
# Epoch 13/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9376 - accuracy: 0.4933   
# Epoch 13: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep13.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1719s 770ms/step - loss: 0.9376 - accuracy: 0.4933 - val_loss: 185.9291 - val_accuracy: 0.3333 - lr: 1.0000e-04
# Epoch 14/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9274 - accuracy: 0.4960   
# Epoch 14: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep14.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1720s 771ms/step - loss: 0.9274 - accuracy: 0.4960 - val_loss: 176.3015 - val_accuracy: 0.3248 - lr: 1.0000e-04
# Epoch 15/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9245 - accuracy: 0.4943   
# Epoch 15: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep15.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1720s 770ms/step - loss: 0.9245 - accuracy: 0.4943 - val_loss: 124.7251 - val_accuracy: 0.3371 - lr: 1.0000e-04
# Epoch 16/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9252 - accuracy: 0.4981   
# Epoch 16: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep16.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1719s 770ms/step - loss: 0.9252 - accuracy: 0.4981 - val_loss: 171.6130 - val_accuracy: 0.3362 - lr: 1.0000e-04
# Epoch 17/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9247 - accuracy: 0.4949   
# Epoch 17: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep17.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1719s 770ms/step - loss: 0.9247 - accuracy: 0.4949 - val_loss: 103.3181 - val_accuracy: 0.3321 - lr: 1.0000e-04
# Epoch 18/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9213 - accuracy: 0.5024   
# Epoch 18: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep18.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1719s 770ms/step - loss: 0.9213 - accuracy: 0.5024 - val_loss: 86.1349 - val_accuracy: 0.3289 - lr: 1.0000e-04
# Epoch 19/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9195 - accuracy: 0.5044   
# Epoch 19: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep19.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1729s 775ms/step - loss: 0.9195 - accuracy: 0.5044 - val_loss: 149.8441 - val_accuracy: 0.3235 - lr: 1.0000e-04
# Epoch 20/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9201 - accuracy: 0.4975   
# Epoch 20: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep20.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1719s 770ms/step - loss: 0.9201 - accuracy: 0.4975 - val_loss: 189.2009 - val_accuracy: 0.3305 - lr: 1.0000e-04
# Epoch 21/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9196 - accuracy: 0.5063   
# Epoch 21: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep21.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1720s 770ms/step - loss: 0.9196 - accuracy: 0.5063 - val_loss: 231.6897 - val_accuracy: 0.3327 - lr: 1.0000e-04
# Epoch 22/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9170 - accuracy: 0.5004   
# Epoch 22: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep22.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1719s 770ms/step - loss: 0.9170 - accuracy: 0.5004 - val_loss: 189.8557 - val_accuracy: 0.3371 - lr: 1.0000e-04
# Epoch 23/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9121 - accuracy: 0.5048   
# Epoch 23: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep23.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1719s 770ms/step - loss: 0.9121 - accuracy: 0.5048 - val_loss: 279.8630 - val_accuracy: 0.3286 - lr: 1.0000e-04
# Epoch 24/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9085 - accuracy: 0.5067   
# Epoch 24: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep24.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1720s 771ms/step - loss: 0.9085 - accuracy: 0.5067 - val_loss: 313.7559 - val_accuracy: 0.3295 - lr: 1.0000e-04
# Epoch 25/25
# 2232/2232 [==============================] - ETA: 0s - loss: 0.9086 - accuracy: 0.5024   
# Epoch 25: saving model to E:/CNN//outputs/sexta_geracao\cnn_checkpoint_ep25.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 2232/2232 [==============================] - 1727s 774ms/step - loss: 0.9086 - accuracy: 0.5024 - val_loss: 319.3827 - val_accuracy: 0.3435 - lr: 1.0000e-04
# Traceback (most recent call last):