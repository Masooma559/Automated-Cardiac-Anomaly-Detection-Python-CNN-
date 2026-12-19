import os, glob, random, shutil, urllib.request
import numpy as np, wfdb, tensorflow as tf
from PIL import Image
from pyts.image import GramianAngularField
from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score

random.seed(42); np.random.seed(42)

# Inter-patient split (DS1 train/val, DS2 test)
DS1 = ['101','106','108','109','112','114','115','116','118','119','122','124',
       '201','203','205','207','208','209','215','220','223','230']
DS2 = ['100','103','105','111','113','117','121','123','200','202','210','212',
       '213','214','219','221','222','228','231','232','233','234']
VAL = ['118','119','203','207','215']
TRAIN = [r for r in DS1 if r not in VAL]
TEST = DS2

NORMAL = ['N']
ANOMALY = ['V','A','a','J','S','F','e','j','E','L','R']
PRE, POST = 90, 90
gaf = GramianAngularField(image_size=64, method='summation')

# 1. Download MIT-BIH records
os.makedirs('mitdb', exist_ok=True)
for rec in DS1 + DS2:
    for ext in ['dat', 'hea', 'atr']:
        path = f'mitdb/{rec}.{ext}'
        if not os.path.exists(path):
            urllib.request.urlretrieve(
                f'https://physionet.org/files/mitdb/1.0.0/{rec}.{ext}', path)

# 2. Heartbeats -> GAF images
def get_beats(rec):
    r = wfdb.rdrecord(f'mitdb/{rec}')
    a = wfdb.rdann(f'mitdb/{rec}', 'atr')
    sig = r.p_signal[:, 0]
    out = []
    for s, sym in zip(a.sample, a.symbol):
        if sym in NORMAL: lab = 'normal'
        elif sym in ANOMALY: lab = 'anomaly'
        else: continue
        if s - PRE < 0 or s + POST > len(sig): continue
        out.append((sig[s-PRE:s+POST], lab, rec))
    return out

def build(records, split, cap):
    pool = {'normal': [], 'anomaly': []}
    for rec in records:
        for beat, lab, r in get_beats(rec):
            pool[lab].append((beat, r))
    for lab, items in pool.items():
        random.shuffle(items)
        items = items[:cap]
        os.makedirs(f'split/{split}/{lab}', exist_ok=True)
        for i, (beat, r) in enumerate(items):
            img = gaf.fit_transform(beat.reshape(1, -1))[0]
            img = ((img + 1) / 2 * 255).astype(np.uint8)
            Image.fromarray(img).save(f'split/{split}/{lab}/rec{r}_{i}.png')
        print(split, lab, len(items))

shutil.rmtree('split', ignore_errors=True)
build(TRAIN, 'train', 10000)
build(VAL, 'val', 500)
build(TEST, 'test', 1000)

# 3. Leakage check: no record may appear in two splits
def recs(split):
    return {os.path.basename(f).split('_')[0] for f in glob.glob(f'split/{split}/*/*.png')}
assert not (recs('train') & recs('val')) and not (recs('train') & recs('test')) \
       and not (recs('val') & recs('test')), "Leak: a record is shared between splits"
print("Leakage check passed")

# 4. Data (normal=0, anomaly=1)
kw = dict(image_size=(64, 64), batch_size=32, color_mode='grayscale',
          class_names=['normal', 'anomaly'])
train_ds = tf.keras.utils.image_dataset_from_directory('split/train', seed=123, **kw)
val_ds = tf.keras.utils.image_dataset_from_directory('split/val', **kw)
test_ds = tf.keras.utils.image_dataset_from_directory('split/test', shuffle=False, **kw)

# 5. Model
def build_model():
    m = models.Sequential([layers.Input(shape=(64, 64, 1)), layers.Rescaling(1./255)])
    for f in (32, 64, 128):
        m.add(layers.Conv2D(f, (3, 3), padding='same'))
        m.add(layers.BatchNormalization())
        m.add(layers.Activation('relu'))
        m.add(layers.MaxPooling2D((2, 2)))
    m.add(layers.GlobalAveragePooling2D())
    m.add(layers.Dense(64, activation='relu'))
    m.add(layers.Dropout(0.5))
    m.add(layers.Dense(1, activation='sigmoid'))   # probability of ANOMALY
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss='binary_crossentropy', metrics=['accuracy'])
    return m

# 6. Train with 5 seeds, evaluate once per seed on unseen patients (cutoff 0.5)
y_true = np.concatenate([y.numpy() for _, y in test_ds])
results = []
for seed in [1, 2, 3, 4, 5]:
    tf.keras.utils.set_random_seed(seed)
    m = build_model()
    cb = [callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True),
          callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)]
    m.fit(train_ds, validation_data=val_ds, epochs=40, callbacks=cb, verbose=0)
    y_pred = (m.predict(test_ds, verbose=0).ravel() > 0.5).astype(int)
    results.append([accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average='macro'),
                    recall_score(y_true, y_pred), precision_score(y_true, y_pred)])
    print(f"seed {seed}: acc={results[-1][0]:.3f} recall={results[-1][2]:.3f}")
    if seed == 1:
        m.save('final_model.keras')   # model used by the demo

r = np.array(results)
for name, i in [('Accuracy', 0), ('Macro F1', 1), ('Anomaly recall', 2), ('Anomaly precision', 3)]:
    print(f"{name}: {r[:, i].mean():.3f} ± {r[:, i].std():.3f}")
