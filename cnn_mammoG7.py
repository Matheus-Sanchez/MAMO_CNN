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
EXPERIMENTO = "setima_geracao"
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
    img_size       = 768,
    channels       = 1,
    num_classes    = 3,
    conv_blocks    = 6,
    filters_init   = 32,
    kernel_size    = 5,
    pool_size      = 2,
    dropout_rate   = 0.30,
    dense_units    = 256,
    lr             = 1e-4,
    batch_size     = 4,
    epochs         = 15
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
    img = tf.image.rot90(img, k=tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32))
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

    for i in range(hp['conv_blocks']):
        x = layers.Conv2D(filters, hp['kernel_size'], padding='same', activation='swish')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(filters, hp['kernel_size'], padding='same', activation='swish')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPool2D(hp['pool_size'])(x)
        filters *= 2

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(hp['dense_units'], activation='swish')(x)
    x = layers.Dropout(hp['dropout_rate'])(x)
    outputs = layers.Dense(hp['num_classes'], activation='softmax')(x)

    model = models.Model(inputs, outputs)
    model.compile(
    optimizer = tf.keras.optimizers.RMSprop(learning_rate=hp['lr']),
    loss='sparse_categorical_crossentropy',
    metrics=[
        'accuracy'
    ]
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

with open(hist_path, "w") as f:
    json.dump({k: [float(v) for v in vlist] for k, vlist in history.history.items()}, f)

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
#  input_1 (InputLayer)        [(None, 768, 768, 1)]     0

#  conv2d (Conv2D)             (None, 768, 768, 32)      832

#  batch_normalization (BatchN  (None, 768, 768, 32)     128
#  ormalization)

#  conv2d_1 (Conv2D)           (None, 768, 768, 32)      25632

#  batch_normalization_1 (Batc  (None, 768, 768, 32)     128
#  hNormalization)

#  max_pooling2d (MaxPooling2D  (None, 384, 384, 32)     0
#  )

#  conv2d_2 (Conv2D)           (None, 384, 384, 64)      51264

#  batch_normalization_2 (Batc  (None, 384, 384, 64)     256
#  hNormalization)

#  conv2d_3 (Conv2D)           (None, 384, 384, 64)      102464

#  batch_normalization_3 (Batc  (None, 384, 384, 64)     256
#  hNormalization)

#  max_pooling2d_1 (MaxPooling  (None, 192, 192, 64)     0
#  2D)

#  conv2d_4 (Conv2D)           (None, 192, 192, 128)     204928

#  batch_normalization_4 (Batc  (None, 192, 192, 128)    512
#  hNormalization)

#  conv2d_5 (Conv2D)           (None, 192, 192, 128)     409728

#  batch_normalization_5 (Batc  (None, 192, 192, 128)    512
#  hNormalization)

#  max_pooling2d_2 (MaxPooling  (None, 96, 96, 128)      0
#  2D)

#  conv2d_6 (Conv2D)           (None, 96, 96, 256)       819456

#  batch_normalization_6 (Batc  (None, 96, 96, 256)      1024
#  hNormalization)

#  conv2d_7 (Conv2D)           (None, 96, 96, 256)       1638656

#  batch_normalization_7 (Batc  (None, 96, 96, 256)      1024
#  hNormalization)

#  max_pooling2d_3 (MaxPooling  (None, 48, 48, 256)      0
#  2D)

#  conv2d_8 (Conv2D)           (None, 48, 48, 512)       3277312

#  batch_normalization_8 (Batc  (None, 48, 48, 512)      2048
#  hNormalization)

#  conv2d_9 (Conv2D)           (None, 48, 48, 512)       6554112

#  batch_normalization_9 (Batc  (None, 48, 48, 512)      2048
#  hNormalization)

#  max_pooling2d_4 (MaxPooling  (None, 24, 24, 512)      0
#  2D)

#  conv2d_10 (Conv2D)          (None, 24, 24, 1024)      13108224

#  batch_normalization_10 (Bat  (None, 24, 24, 1024)     4096
#  chNormalization)

#  conv2d_11 (Conv2D)          (None, 24, 24, 1024)      26215424

#  batch_normalization_11 (Bat  (None, 24, 24, 1024)     4096
#  chNormalization)

#  max_pooling2d_5 (MaxPooling  (None, 12, 12, 1024)     0
#  2D)

#  global_average_pooling2d (G  (None, 1024)             0
#  lobalAveragePooling2D)

#  dense (Dense)               (None, 256)               262400

#  dropout (Dropout)           (None, 256)               0

#  dense_1 (Dense)             (None, 3)                 771

# =================================================================
# Total params: 52,687,331
# Trainable params: 52,679,267
# Non-trainable params: 8,064
# _________________________________________________________________
# Epoch 1/15
# 2025-05-19 12:02:38.139048: I tensorflow/stream_executor/cuda/cuda_dnn.cc:384] Loaded cuDNN version 8600
# 2025-05-19 12:02:40.680679: I tensorflow/stream_executor/cuda/cuda_blas.cc:1614] TensorFloat-32 will be used for the matrix multiplication. This will only be logged once.
# 4463/4463 [==============================] - ETA: 0s - loss: 0.9759 - accuracy: 0.5242      
# Epoch 1: saving model to E:/CNN//outputs/setima_geracao\cnn_checkpoint_ep01.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 4463/4463 [==============================] - 4041s 895ms/step - loss: 0.9759 - accuracy: 0.5242 - val_loss: 1.0050 - val_accuracy: 0.5302 - lr: 1.0000e-04
# Epoch 2/15
# 4463/4463 [==============================] - ETA: 0s - loss: 0.8659 - accuracy: 0.5749
# Epoch 2: saving model to E:/CNN//outputs/setima_geracao\cnn_checkpoint_ep02.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 4463/4463 [==============================] - 3978s 891ms/step - loss: 0.8659 - accuracy: 0.5749 - val_loss: 0.8802 - val_accuracy: 0.5924 - lr: 1.0000e-04
# Epoch 3/15
# 4463/4463 [==============================] - ETA: 0s - loss: 0.8192 - accuracy: 0.6038
# Epoch 3: saving model to E:/CNN//outputs/setima_geracao\cnn_checkpoint_ep03.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 4463/4463 [==============================] - 3980s 892ms/step - loss: 0.8192 - accuracy: 0.6038 - val_loss: 0.7751 - val_accuracy: 0.6178 - lr: 1.0000e-04
# Epoch 4/15
# 4463/4463 [==============================] - ETA: 0s - loss: 0.8050 - accuracy: 0.6101 
# Epoch 4: saving model to E:/CNN//outputs/setima_geracao\cnn_checkpoint_ep04.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr 
# 4463/4463 [==============================] - 4471s 1s/step - loss: 0.8050 - accura4463/4463 [==============================] - 4471s 1s/step - loss: 0.8050 - accuracy: 0.6101 - val_loss: 0.7974 - val_accuracy: 0.5943 - lr: 1.0000e-04
# Epoch 5/15
# 2272/4463 [==============>...............] - ETA: 35:35 - loss: 0.8027 - accuracy:                                                                                         0.612273/4463 [==============>...............] - ETA: 35:34 - loss: 0.8026 - accu                                                                                        racy: 0.612274/4463 [==============>...............] - ETA: 35:33 - loss: 0.8024 - accuracy: 0.612275/4463 [==============>...............] - ETA: 35:32 - loss: 0.8024 - accuracy: 0.612276/4463 [==============>...............] - ETA: 35:31 - loss: 0.8028 - accuracy: 0.612277/4463 [==============>...............] - ETA: 35:30 - loss: 0.8026 - accuracy: 0.612278/4463 [==============>...............] - ETA: 35:29 - loss: 0.8024 - accuracy: 0.612279/4463 [==============>...............] - ETA: 35:28 - loss: 0.8024 - accuracy: 0.612280/4463 [==============>...............] - ETA: 35:27 - loss: 0.8022 - accuracy: 0.612281/4463 [======2293/4463 [=========2294/4463 [==============>...............] - ETA: 35:13 - loss: 0.8017 - accuracy:2295/4463 [==============>...............] - ETA: 35:12 - loss: 0.8016 - accuracy:2296/4463 [==============>...............] - ETA: 35:11 - loss: 0.8015 - accuracy:2297/4463 [==============>...............] - ETA: 35:10 - loss: 0.8013 - accuracy:2298/4463 [==============>...............] - ETA: 35:09 - loss: 0.8011 - accuracy:2299/4463 [==============>...............] - ETA: 35:08 - loss: 0.8014 - accuracy:23002302/4463 [==============>............4463/4463 [==============================] - ETA: 0s - loss: 0.7992 - accuracy: 0.6129   
# Epoch 5: saving model to E:/CNN//outputs/setima_geracao\cnn_checkpoint_ep05.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 4463/4463 [==============================] - 4549s 1s/step - loss: 0.7992 - accuracy: 0.6129 - val_loss: 0.7655 - val_accuracy: 0.6286 - lr: 1.0000e-04
# Epoch 6/15
# 4463/4463 [==============================] - ETA: 0s - loss: 0.7954 - accuracy: 0.6156         
# Epoch 6: saving model to E:/CNN//outputs/setima_geracao\cnn_checkpoint_ep06.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 4463/4463 [==============================] - 4565s 1s/step - loss: 0.7954 - accuracy: 0.6156 - val_loss: 0.7637 - val_accuracy: 0.6289 - lr: 1.0000e-04
# Epoch 7/15
# 4463/4463 [==============================] - ETA: 0s - loss: 0.7871 - accuracy: 0.6223     
# Epoch 7: saving model to E:/CNN//outputs/setima_geracao\cnn_checkpoint_ep07.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 4463/4463 [==============================] - 4520s 1s/step - loss: 0.7871 - accuracy: 0.6223 - val_loss: 0.8157 - val_accuracy: 0.6340 - lr: 1.0000e-04
# Epoch 8/15
# 4463/4463 [==============================] - ETA: 0s - loss: 0.7834 - accuracy: 0.6223     
# Epoch 8: saving model to E:/CNN//outputs/setima_geracao\cnn_checkpoint_ep08.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 4463/4463 [==============================] - 4379s 981ms/step - loss: 0.7834 - accuracy: 0.6223 - val_loss: 0.7976 - val_accuracy: 0.5765 - lr: 1.0000e-04
# Epoch 9/15
# 4463/4463 [==============================] - ETA: 0s - loss: 0.7816 - accuracy: 0.6235     
# Epoch 9: saving model to E:/CNN//outputs/setima_geracao\cnn_checkpoint_ep09.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 4463/4463 [==============================] - 4351s 975ms/step - loss: 0.7816 - accuracy: 0.6235 - val_loss: 0.7875 - val_accuracy: 0.6156 - lr: 1.0000e-04
# Epoch 10/15
# 4463/4463 [==============================] - ETA: 0s - loss: 0.7783 - accuracy: 0.6281     
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 4463/4463 [==============================] - 4353s 975ms/step - loss: 0.7783 - accuracy: 0.6281 - val_loss: 0.7615 - val_accuracy: 0.6292 - lr: 1.0000e-04
# Epoch 11/15
# 4463/4463 [==============================] - ETA: 0s - loss: 0.7725 - accuracy: 0.6305
# Epoch 11: saving model to E:/CNN//outputs/setima_geracao\cnn_checkpoint_ep11.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 4463/4463 [==============================] - 4352s 975ms/step - loss: 0.7725 - accuracy: 0.6305 - val_loss: 0.7905 - val_accuracy: 0.6273 - lr: 1.0000e-04
# Epoch 12/15
# 4463/4463 [==============================] - ETA: 0s - loss: 0.7721 - accuracy: 0.6300
# Epoch 12: saving model to E:/CNN//outputs/setima_geracao\cnn_checkpoint_ep12.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 4463/4463 [==============================] - 4406s 987ms/step - loss: 0.7721 - accuracy: 0.6300 - val_loss: 0.7705 - val_accuracy: 0.6254 - lr: 1.0000e-04
# Epoch 13/15
# 4463/4463 [==============================] - ETA: 0s - loss: 0.7730 - accuracy: 0.6296     
# Epoch 13: saving model to E:/CNN//outputs/setima_geracao\cnn_checkpoint_ep13.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 4463/4463 [==============================] - 4388s 983ms/step - loss: 0.7730 - accuracy: 0.6296 - val_loss: 0.7700 - val_accuracy: 0.6340 - lr: 1.0000e-04
# Epoch 14/15
# 4463/4463 [==============================] - ETA: 0s - loss: 0.7666 - accuracy: 0.6331     
# Epoch 14: saving model to E:/CNN//outputs/setima_geracao\cnn_checkpoint_ep14.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 4463/4463 [==============================] - 4376s 981ms/step - loss: 0.7666 - accuracy: 0.6331 - val_loss: 0.7639 - val_accuracy: 0.6267 - lr: 1.0000e-04
# Epoch 15/15
# 4463/4463 [==============================] - ETA: 0s - loss: 0.7663 - accuracy: 0.6347     
# Epoch 15: saving model to E:/CNN//outputs/setima_geracao\cnn_checkpoint_ep15.h5
# WARNING:tensorflow:Early stopping conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy
# WARNING:tensorflow:Learning rate reduction is conditioned on metric `val_auc` which is not available. Available metrics are: loss,accuracy,val_loss,val_accuracy,lr
# 4463/4463 [==============================] - 4374s 980ms/step - loss: 0.7663 - accuracy: 0.6347 - val_loss: 0.7585 - val_accuracy: 0.6251 - lr: 1.0000e-04
# ✅ Histórico salvo em: E:/CNN//outputs/setima_geracao\history_20250520_060720_bebb48.json
# WARNING:absl:Found untraced functions such as _jit_compiled_convolution_op, _jit_compiled_convolution_op, _jit_compiled_convolution_op, _jit_compiled_convolution_op, _jit_compiled_convolution_op while saving (showing 5 of 12). These functions will not be directly callable after loading.
# 2025-05-20 06:07:28.599622: W tensorflow/compiler/mlir/lite/python/tf_tfl_flatbuffer_helpers.cc:362] Ignored output_format.
# 2025-05-20 06:07:28.599769: W tensorflow/compiler/mlir/lite/python/tf_tfl_flatbuffer_helpers.cc:365] Ignored drop_control_dependency.
# 2025-05-20 06:07:28.601564: I tensorflow/cc/saved_model/reader.cc:45] Reading SavedModel from: C:\Users\maths\AppData\Local\Temp\tmpnip36n3e
# 2025-05-20 06:07:28.611763: I tensorflow/cc/saved_model/reader.cc:89] Reading meta graph with tags { serve }
# 2025-05-20 06:07:28.611860: I tensorflow/cc/saved_model/reader.cc:130] Reading SavedModel debug info (if present) from: C:\Users\maths\AppData\Local\Temp\tmpnip36n3e
# 2025-05-20 06:07:28.653800: I tensorflow/compiler/mlir/mlir_graph_optimization_pass.cc:354] MLIR V1 optimization pass is not enabled
# 2025-05-20 06:07:28.657962: I tensorflow/cc/saved_model/loader.cc:229] Restoring SavedModel bundle.
# 2025-05-20 06:07:29.060717: I tensorflow/cc/saved_model/loader.cc:213] Running initialization op on SavedModel bundle at path: C:\Users\maths\AppData\Local\Temp\tmpnip36n3e
# 2025-05-20 06:07:29.099725: I tensorflow/cc/saved_model/loader.cc:305] SavedModel load for tags { serve }; Status: success: OK. Took 498145 microseconds.
# 2025-05-20 06:07:29.236801: I tensorflow/compiler/mlir/tensorflow/utils/dump_mlir_util.cc:268] disabling MLIR crash reproducer, set env var `MLIR_CRASH_REPRODUCER_DIRECTORY` to enable.

# ✅ Treinamento finalizado.