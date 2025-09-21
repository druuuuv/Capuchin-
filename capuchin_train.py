# ===== 0. Setup & Download =====
import kagglehub, os, glob, numpy as np
path = kagglehub.dataset_download("kenjee/z-by-hp-unlocked-challenge-3-signal-processing")
print("Dataset path:", path)

# OPTIONAL: pick stable modern TF (CPU). Comment out if your env is pinned.
# !pip install -q "tensorflow>=2.12,<2.16" "tensorflow-io>=0.32" matplotlib

import tensorflow as tf
import tensorflow_io as tfio
from matplotlib import pyplot as plt

AUTOTUNE = tf.data.AUTOTUNE

# Root folders based on the downloaded dataset
POS_DIR = os.path.join(path, "Parsed_Capuchinbird_Clips")
NEG_DIR = os.path.join(path, "Parsed_Not_Capuchinbird_Clips")
FOREST_DIR = os.path.join(path, "Forest Recordings")  # note the space

# Sanity check a couple of files
cap_one = sorted(glob.glob(os.path.join(POS_DIR, "*.wav")))[0]
not_one = sorted(glob.glob(os.path.join(NEG_DIR, "*.wav")))[0]
print(cap_one, "\n", not_one)

# ===== 1. Audio loading helpers (16k mono) =====
def load_wav_16k_mono(filename):
    """Load wav -> mono float32 @16k."""
    file_contents = tf.io.read_file(filename)
    wav, sample_rate = tf.audio.decode_wav(file_contents, desired_channels=1)  # [T,1]
    wav = tf.squeeze(wav, axis=-1)  # [T]
    sample_rate = tf.cast(sample_rate, tf.int64)
    wav = tfio.audio.resample(wav, rate_in=sample_rate, rate_out=16000)
    return wav

def load_mp3_16k_mono(filename):
    """Load mp3 -> mono float32 @16k using tfio."""
    audio = tfio.audio.AudioIOTensor(filename)
    tensor = tf.cast(audio.to_tensor(), tf.float32)  # [T, channels]
    if tf.shape(tensor)[1] > 1:
        tensor = tf.reduce_mean(tensor, axis=1)  # average channels -> [T]
    else:
        tensor = tf.squeeze(tensor, axis=1)
    wav = tfio.audio.resample(tensor, rate_in=tf.cast(audio.rate, tf.int64), rate_out=16000)
    return wav

# Quick visual check (won’t crash if you’re headless)
try:
    w1 = load_wav_16k_mono(cap_one)
    w0 = load_wav_16k_mono(not_one)
    plt.plot(w1.numpy()); plt.plot(w0.numpy()); plt.title("Waveforms"); plt.show()
except Exception as e:
    print("Plot skipped:", e)

# ===== 2. Dataset of file paths with labels =====
pos_files = sorted(glob.glob(os.path.join(POS_DIR, "*.wav")))
neg_files = sorted(glob.glob(os.path.join(NEG_DIR, "*.wav")))
print(f"#pos={len(pos_files)}  #neg={len(neg_files)}")

pos_ds = tf.data.Dataset.from_tensor_slices((pos_files, tf.ones((len(pos_files),), tf.int32)))
neg_ds = tf.data.Dataset.from_tensor_slices((neg_files, tf.zeros((len(neg_files),), tf.int32)))
files_ds = pos_ds.concatenate(neg_ds)

# ===== 3. Preprocess -> spectrogram =====
# We will use 3.0s windows (48000 samples @16k), STFT(320, 32)
CLIP_LEN = 48000
FRAME_LEN = 320
FRAME_STEP = 32
# Derived STFT sizes:
FRAMES = 1 + (CLIP_LEN - FRAME_LEN) // FRAME_STEP  # 1491
BINS = FRAME_LEN // 2 + 1                           # 161

def pad_or_trim_48k(wav):
    n = tf.shape(wav)[0]
    if_true = lambda: tf.concat([tf.zeros(CLIP_LEN - n, tf.float32), wav], axis=0)  # left-pad zeros
    if_false = lambda: wav[:CLIP_LEN]
    return tf.cond(n < CLIP_LEN, if_true, if_false)

def to_spectrogram(wav):
    spec = tf.signal.stft(wav, frame_length=FRAME_LEN, frame_step=FRAME_STEP)  # [frames, bins]
    spec = tf.abs(spec)
    spec = tf.expand_dims(spec, axis=-1)  # [frames, bins, 1]
    return spec

def preprocess(file_path, label):
    wav = load_wav_16k_mono(file_path)
    wav = pad_or_trim_48k(wav)
    spec = to_spectrogram(wav)
    spec = tf.ensure_shape(spec, [FRAMES, BINS, 1])  # static shape required for Keras
    label = tf.cast(label, tf.float32)
    return spec, label

# Pipeline
data = (files_ds
        .shuffle(buffer_size=len(pos_files)+len(neg_files), reshuffle_each_iteration=True)
        .map(preprocess, num_parallel_calls=AUTOTUNE)
        .cache()
        .batch(16)
        .prefetch(AUTOTUNE))

# Split (simple take/skip; adjust counts if your dataset differs)
train = data.take(36)
test  = data.skip(36).take(15)

# ===== 4. Model =====
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, Dense, Flatten, BatchNormalization, MaxPool2D, Dropout
from tensorflow.keras.optimizers import Adam

model = Sequential([
    # input: (1491, 161, 1)
    Conv2D(16, (3,3), activation='relu', input_shape=(FRAMES, BINS, 1)),
    BatchNormalization(),
    MaxPool2D((2,2)),
    Conv2D(32, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPool2D((2,2)),
    Conv2D(64, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPool2D((2,2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(3e-4),
    loss='binary_crossentropy',
    metrics=[tf.keras.metrics.Precision(name='precision'),
             tf.keras.metrics.Recall(name='recall')]
)

model.summary()

# ===== 5. Train & plot =====
hist = model.fit(train, epochs=6, validation_data=test)

plt.title('Loss');      plt.plot(hist.history['loss']);       plt.plot(hist.history['val_loss']);       plt.legend(['train','val']); plt.show()
plt.title('Precision'); plt.plot(hist.history['precision']);  plt.plot(hist.history['val_precision']);  plt.legend(['train','val']); plt.show()
plt.title('Recall');    plt.plot(hist.history['recall']);     plt.plot(hist.history['val_recall']);     plt.legend(['train','val']); plt.show()

# ===== 6. Single-batch prediction =====
X_test, y_test = next(test.as_numpy_iterator())
probs = model.predict(X_test)
preds = (probs.squeeze() > 0.5).astype(int)
print("y_true:", y_test.astype(int))
print("y_pred:", preds)

# ===== 7. Sliding-window inference over forest recordings =====
# Use 3s window (48000) with 3s stride for simplicity.
def window_spectrogram_ds(wav_16k, seq_len=CLIP_LEN, stride=CLIP_LEN):
    wav_16k = tf.cast(wav_16k, tf.float32)
    ds = tf.keras.utils.timeseries_dataset_from_array(
        data=wav_16k,
        targets=None,
        sequence_length=seq_len,
        sequence_stride=stride,
        shuffle=False,
        batch_size=1
    )
    def _map(x):
        x = tf.squeeze(x, axis=0)                 # [seq_len]
        x = pad_or_trim_48k(x)                    # ensure 48k
        x = to_spectrogram(x)                     # [FRAMES, BINS, 1]
        x = tf.ensure_shape(x, [FRAMES, BINS, 1])
        return x
    return ds.map(_map, num_parallel_calls=AUTOTUNE)

results = {}
for file in sorted(os.listdir(FOREST_DIR)):
    fp = os.path.join(FOREST_DIR, file)
    if not (fp.endswith(".mp3") or fp.endswith(".wav")):
        continue
    wav = load_mp3_16k_mono(fp) if fp.endswith(".mp3") else load_wav_16k_mono(fp)
    ds = window_spectrogram_ds(wav, seq_len=CLIP_LEN, stride=CLIP_LEN).batch(64)
    probs = model.predict(ds)
    preds = (probs.squeeze() > 0.5).astype(int).tolist()
    # Collapse consecutive 1's to one detection (groupby trick)
    from itertools import groupby
    collapsed = [k for k, g in groupby(preds)]
    calls = int(np.sum(collapsed))
    results[file] = {"windows": len(preds), "detections": int(sum(preds)), "collapsed_calls": calls}

print(results)

# ===== 8. Export collapsed call counts =====
import csv
with open('results.csv', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['recording', 'collapsed_capuchin_calls'])
    for k, v in results.items():
        w.writerow([k, v["collapsed_calls"]])
print("Wrote results.csv")
