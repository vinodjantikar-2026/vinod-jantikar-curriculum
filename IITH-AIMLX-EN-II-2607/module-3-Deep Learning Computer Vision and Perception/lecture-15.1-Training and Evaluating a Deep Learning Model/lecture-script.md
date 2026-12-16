# <font color='#1d4ed8'>Lecture Script: Training and Evaluating a Deep Learning Model</font>

---

## <font color='blue'>Agenda</font>

The lecture runs as four topics. Each topic ends with a quiz.

| Topic | What we do | Learning objectives covered | Minutes |
|:-:|:--|:--|:-:|
| 1 | Train the network and plot its history | Train a Keras neural network on real data in Google Colab and monitor accuracy and loss using training history plots made with Matplotlib | 30 |
| 2 | Score it once on scooters it never saw | evaluate the trained model on a held-out test set and interpret what the test accuracy means | 25 |
| 3 | Catch a big network memorising | identify at least one sign of overfitting from the training versus validation loss curves | 30 |
| 4 | Add dropout and compare the curves | Add a Dropout layer to your Keras model in Google Colab and retrain; plot the training and validation accuracy curves before and after adding dropout; observe how dropout reduces the gap between training and validation accuracy and understand why randomly switching off neurons during training helps the model not rely on any single path through the network | 25 |
| — | Closing: Outcome & Summary | | 10 |
| | **Total** | | **120** |

> <font color="red">**🎯 Instructor Note**</font> Pace: Topics 1 and 3 carry the session, so let learners read every curve themselves. Topic 2 is short on code but long on meaning: spend the time on what 0.900 does and does not promise.

---

## <font color='blue'>Scenario</font>

A note from the service head of an Ather-style electric scooter company:

> "Every week our app can send a 'book a service' alert to riders. If we alert a scooter that is fine, the rider loses a morning at the service centre for nothing. If we miss a scooter whose motor is wearing out, it can stop on the road. We have readings and service results for 150 scooters. I want a network that decides who gets the alert, and I want to know how often it will be right on scooters it has never seen."

Each scooter has seven readings and one result:

| Column | Meaning | Range |
|:--|:--|:--|
| `km_since_service` | Kilometres since the last service | 400 to 9,000 |
| `motor_temp_peak_c` | Hottest the motor got last month (°C) | 45 to 95 |
| `vibration_mm_s` | Motor vibration (mm/s) | 0.5 to 9.0 |
| `hill_ride_pct` | Share of riding on slopes (%) | 0 to 60 |
| `avg_load_kg` | Usual rider plus pillion weight (kg) | 55 to 178 |
| `battery_cycles` | Full charges so far | 40 to 898 |
| `rain_days` | Days ridden in rain last month | 0 to 25 |
| `needs_service` | 1 if the workshop found motor wear within 30 days, else 0 | 71 of 150 are 1 |

> <font color="red">**🎯 Instructor Note**</font> The company is only the setting; `scooter_service.csv` (150 rows) is invented for teaching. Scooters SC7003 and SC7004 share four readings on purpose. Outputs came from TensorFlow 2.17 with Keras 3.16 on CPU; Colab's newer TensorFlow shows the same pattern, but the exact decimals can differ.

---

## <font color='blue'>Problem Statement</font>

Last month an engineer trained a large network on all the scooters for 300 epochs. In the review meeting they showed one number: **100% accurate**. The team nearly switched the alerts on. Then the service head asked one question: "Accurate on which scooters?" Nobody had checked a single scooter the network had not already learned from.

> <font color='purple'>**How accurate is the service-alert network on scooters it has never seen, how do we spot the moment it starts memorising, and can dropout stop it?**</font>

> <font color="red">**🎯 Instructor Note**</font> Poll: "The network scored 100% on its training scooters. On new scooters it will score: A) about 100%, B) about 90%, C) about 50%, D) we cannot know without scooters it never saw." Give learners 30 seconds to respond in chat. Reveal the answer in the Closing.

---

## <font color='blue'>What We Will Use</font>

The Keras workflow from the last session (`Sequential`, `Dense`, `compile`, `fit`, `evaluate`), now with a closer look at what `fit` records, in Google Colab.

| Topic | Tools | In one line |
|:-:|:--|:--|
| 1 | `fit(..., validation_split=0.2)`, `history.history`, `plt.subplots` | Train while holding back validation scooters, then plot loss and accuracy per epoch |
| 2 | `model.evaluate`, `model.predict` on the test set | Score the network once on 30 scooters it never saw |
| 3 | A bigger network, `np.argmin`, training vs validation loss plot | Find the epoch where validation loss turns upward |
| 4 | `keras.layers.Dropout(0.5)` | Switch off random neurons during training and compare the accuracy gap |

---

## <font color='blue'>How: Walking Through the Service Alerts</font>

```mermaid
flowchart LR
    A["Topic 1<br>Train and plot history"] --> B["Topic 2<br>Test on unseen scooters"]
    B --> C["Topic 3<br>Spot overfitting"]
    C --> D["Topic 4<br>Add dropout"]
    D --> E["Closing<br>Which network sends alerts"]
    style A fill:#2563eb,stroke:#1e3a8a,color:#ffffff
    style B fill:#16a34a,stroke:#14532d,color:#ffffff
    style C fill:#b45309,stroke:#78350f,color:#ffffff
    style D fill:#7c3aed,stroke:#4c1d95,color:#ffffff
    style E fill:#dc2626,stroke:#7f1d1d,color:#ffffff
```

---

## <font color='blue'>Topic 1: Training and Watching the History</font> `30 min`

> <font color='purple'>**The engineer looked at one number at the end of training. What can we see if we watch every epoch, on scooters held back from learning?**</font>

Last session you built a network with `Sequential` and `Dense`, compiled it with Adam and binary cross-entropy, and trained it with `fit`. In the training-basics session, loss fell epoch by epoch. Today we keep three separate groups of scooters, as in the train/test split from the machine learning sessions, but with one more group in the middle:

| Group | Rows | Used for |
|:--|:-:|:--|
| Training | 96 | The weights learn from these |
| Validation | 24 | Checked after every epoch; never learned from |
| Test | 30 | Kept locked until the network is final, then scored once |

### <font color='green'>Example: Train with a validation set and read the history</font>

> <font color='purple'>**How do training and validation loss move over 80 epochs?**</font>

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("scooter_service.csv")
print(df.shape, "needs service:", df["needs_service"].sum())
X, y = df.drop(columns=["scooter_id", "needs_service"]).to_numpy(), df["needs_service"].to_numpy()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
print(X_train.shape, X_test.shape)
```

**Output**

```
(150, 9) needs service: 71
(120, 7) (30, 7)
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 5** 150 scooters, 71 of them needed a service (47%).
- **Line 6** Seven readings as inputs; `needs_service` as the target.
- **Line 7** 30 scooters go into the **test set** and are not touched again until Topic 2. `stratify=y` keeps the same service share in both parts.
- **Lines 8–9** Scale with the training scooters only, as in the preprocessing session.

**Predict before running: What will happen?** Will validation loss fall as fast as training loss?

> <font color="red">**🎯 Instructor Note**</font> Expected: both fall, with validation slightly higher (0.273 against 0.204 at epoch 80). Many learners expect them to be equal.

```python
import keras
keras.utils.set_random_seed(42)
model = keras.Sequential([keras.Input(shape=(7,)), keras.layers.Dense(16, activation="relu"),
                          keras.layers.Dense(8, activation="relu"), keras.layers.Dense(1, activation="sigmoid")])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
history = model.fit(X_train, y_train, epochs=80, batch_size=16, validation_split=0.2, verbose=0)
h = history.history
print(list(h.keys()))
for e in [1, 10, 20, 40, 60, 80]:
    print(f"epoch {e:>2}: loss {h['loss'][e-1]:.3f}  acc {h['accuracy'][e-1]:.3f}  |  val_loss {h['val_loss'][e-1]:.3f}  val_acc {h['val_accuracy'][e-1]:.3f}")
```

**Output**

```
['accuracy', 'loss', 'val_accuracy', 'val_loss']
epoch  1: loss 0.722  acc 0.500  |  val_loss 0.760  val_acc 0.542
epoch 10: loss 0.624  acc 0.677  |  val_loss 0.669  val_acc 0.667
epoch 20: loss 0.551  acc 0.750  |  val_loss 0.596  val_acc 0.708
epoch 40: loss 0.423  acc 0.833  |  val_loss 0.455  val_acc 0.792
epoch 60: loss 0.304  acc 0.896  |  val_loss 0.340  val_acc 0.875
epoch 80: loss 0.204  acc 0.958  |  val_loss 0.273  val_acc 0.875
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 3–4** 7 inputs, hidden layers of 16 and 8 neurons with ReLU, 1 sigmoid output: the same building blocks as last session.
- **Line 6** `validation_split=0.2` holds back 20% of the training rows. After every epoch Keras scores them, but never learns from them.
- **Line 7** `fit` returns a **History** object. Its `.history` is a dictionary with one list per measure, one value per epoch.
- **Line 8** Four lists: training loss and accuracy, and the same two on the validation scooters (`val_`).
- **Output** Both losses fall together, from 0.722 and 0.760 to 0.204 and 0.273. Validation accuracy climbs from 0.542 to 0.875.

### <font color='green'>Extending it: Plot the training history</font>

> <font color='purple'>**Six printed rows hide 74 epochs. What does the whole history look like?**</font>

```python
import matplotlib.pyplot as plt
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
epochs = range(1, 81)
ax1.plot(epochs, h["loss"], label="training"); ax1.plot(epochs, h["val_loss"], label="validation")
ax1.set_title("Loss per epoch"); ax1.set_xlabel("Epoch"); ax1.legend(); ax1.grid(alpha=0.3)
ax2.plot(epochs, h["accuracy"], label="training"); ax2.plot(epochs, h["val_accuracy"], label="validation")
ax2.set_title("Accuracy per epoch"); ax2.set_xlabel("Epoch"); ax2.legend(); ax2.grid(alpha=0.3)
plt.show()
```

**Output**

<p align="center"><img src="images/01_training_history.png" alt="Two line charts over 80 epochs. Left, loss: training loss falls smoothly from 0.722 to 0.204 and validation loss falls just above it from 0.760 to 0.273. Right, accuracy: training accuracy climbs from 0.500 to 0.958; validation accuracy climbs in steps from 0.542 to 0.875" width="900"></p>

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** Two charts side by side, as with `plt.subplots` in the visualisation session.
- **Lines 4 and 6** Each chart draws the training list and the validation list against the epoch number.

> <font color='green'>**Result**</font> A healthy history: both losses fall and stay close together, and validation accuracy rises with training accuracy. The network is learning patterns that also hold for scooters it does not learn from.

### <font color='green'>Extending it: How big is the validation set?</font>

> <font color='purple'>**Why does validation accuracy move in jumps while training accuracy moves smoothly?**</font>

```python
print(history.params)
n_val = len(X_train) - int(len(X_train) * 0.8)
print("learn from:", len(X_train) - n_val, "| validation:", n_val, "| test (untouched):", len(X_test))
print("one validation scooter moves val accuracy by", round(1 / n_val, 3))
```

**Output**

```
{'verbose': 0, 'epochs': 80, 'steps': 6}
learn from: 96 | validation: 24 | test (untouched): 30
one validation scooter moves val accuracy by 0.042
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** 6 batches per epoch: $\lceil 96 / 16 \rceil = 6$ weight updates.
- **Lines 2–3** Keras keeps the **last** 24 of the 120 training rows for validation, the same 24 every epoch. The split already shuffled the rows, so the last 24 are a fair sample.
- **Line 4** With 24 scooters, validation accuracy can only move in jumps of $1/24 \approx 0.042$.

> <font color='green'>**Result**</font> Validation accuracy is a small sample, so read its trend, not one epoch. Validation loss moves smoothly and is the better curve to watch.

> <font color='#b45309'>**Common mistake**</font> Passing the test set as validation data. The test scooters would then guide every training decision, and their score would no longer be an honest check.

### <font color='purple'>Quiz 1</font>

**Question:** You call `fit(X_train, y_train, validation_split=0.2, ...)` on 120 rows. Which rows does Keras use for validation?

**Options:**
- A) A fresh random 24 rows each epoch
- B) The last 24 rows of `X_train`, the same rows every epoch, never learned from
- C) 24 rows taken from `X_test`
- D) 20% of the columns of `X_train`

**Correct Answer:** B

**Explanation:**
- **A)** Wrong: the validation rows are fixed before training starts; only the training batches are shuffled.
- **B)** Correct: Keras takes the last 20% of the rows ($120 - 96 = 24$) and scores them after every epoch.
- **C)** Wrong: `fit` never sees `X_test`; it only splits the arrays you pass in.
- **D)** Wrong: `validation_split` splits rows (scooters), not columns (readings).

---

## <font color='blue'>Topic 2: The Held-Out Test Set</font> `25 min`

> <font color='purple'>**The validation curves looked healthy. What number can we actually give the service head?**</font>

### <font color='green'>Example: Score the network once on 30 unseen scooters</font>

> <font color='purple'>**How many of the 30 locked-away scooters does the network get right, and how does that compare with doing nothing clever?**</font>

**Predict before running: What will happen?** Will test accuracy be closer to the last validation accuracy (0.875) or to training accuracy (0.958)?

> <font color="red">**🎯 Instructor Note**</font> Expected: 0.900, close to validation. Ask learners why training accuracy is the least trustworthy of the three.

```python
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
pred = (model.predict(X_test, verbose=0).ravel() > 0.5).astype(int)
print("test accuracy:", round(test_acc, 3), "| right:", (pred == y_test).sum(), "of", len(y_test))
print("always say 'no service':", round((y_test == 0).mean(), 3))
print("missed services:", ((pred == 0) & (y_test == 1)).sum(), "| false alarms:", ((pred == 1) & (y_test == 0)).sum())
```

**Output**

```
test accuracy: 0.9 | right: 27 of 30
always say 'no service': 0.533
missed services: 2 | false alarms: 1
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** `evaluate` returns the loss and the accuracy on the test scooters. Weights do not change.
- **Line 2** A score above 0.5 means "send the alert".
- **Line 3** 27 of 30 right: **test accuracy** 0.900.
- **Line 4** A lazy rule that never sends an alert would be right on 16 of 30 (0.533), so 0.900 is real learning, not luck.
- **Line 5** The 3 mistakes split into 2 missed services and 1 false alarm, as in the confusion matrix from the classification metrics session.

> <font color='green'>**Result**</font> On scooters it never saw, the network is right 9 times in 10. That is the number the service head asked for.

### <font color='green'>Extending it: What test accuracy does and does not promise</font>

> <font color='purple'>**How should we read 0.900 next to the training and validation numbers?**</font>

```python
print(f"training {h['accuracy'][-1]:.3f} | validation {h['val_accuracy'][-1]:.3f} | test {test_acc:.3f}")
print("each test scooter is worth", round(100 / len(y_test), 1), "percentage points")
```

**Output**

```
training 0.958 | validation 0.875 | test 0.900
each test scooter is worth 3.3 percentage points
```

#### <font color='#c2410c'>Logic Explanation</font>

| Statement | True? |
|:--|:--|
| "About 9 in 10 new scooters will get the right decision." | Yes: the best single estimate we have. |
| "The network is 90% sure about each scooter." | No: accuracy counts right answers; it says nothing about one scooter's score. |
| "It will be exactly 90% next month." | No: one scooter more or less moves the number by 3.3 points, so 87% or 93% would be no surprise. |
| "Training accuracy (0.958) is the real quality." | No: the network has learned those scooters' answers, so this number is flattering. |

Training, validation and test are close (0.958, 0.875, 0.900), which tells us the network learned general patterns.

> <font color='green'>**Result**</font> Test accuracy is an estimate for new scooters. It is honest only if the test set was used once, after every training choice was made.

> <font color='#b45309'>**Common mistake**</font> Retraining again and again until the test accuracy looks good. Each retry tunes the network to those 30 scooters, and the test score stops being a fair check. Tune with validation; test once.

### <font color='purple'>Quiz 2</font>

**Question:** The service head asks what "test accuracy 0.900 on 30 scooters" means. Which answer is right?

**Options:**
- A) The network was right on 90% of the scooters it trained on
- B) The network is 90% confident on each scooter it checks
- C) On 30 scooters it never saw it was right 27 times, so expect about 9 in 10 new scooters right, give or take a few points
- D) The network will never miss a scooter that needs service

**Correct Answer:** C

**Explanation:**
- **A)** Wrong: that is training accuracy (0.958 here), measured on scooters it learned from.
- **B)** Wrong: accuracy counts right decisions across scooters; it is not a confidence per scooter.
- **C)** Correct: $27/30 = 0.900$ on unseen scooters, and with 30 scooters each one is worth 3.3 points.
- **D)** Wrong: it missed 2 of the 14 test scooters that needed service.

---

## <font color='blue'>Topic 3: Catching Overfitting in the Curves</font> `30 min`

> <font color='purple'>**Our small network is honest. What did the engineer's big network do, and where would the curves have warned us?**</font>

### <font color='green'>Example: Train a big network for 300 epochs</font>

> <font color='purple'>**What happens to training and validation loss when a network with thousands of weights trains for 300 epochs on 96 scooters?**</font>

```python
import numpy as np
def build_big(units=128):
    keras.utils.set_random_seed(42)
    m = keras.Sequential([keras.Input(shape=(7,)), keras.layers.Dense(units, activation="relu"),
                          keras.layers.Dense(units, activation="relu"), keras.layers.Dense(1, activation="sigmoid")])
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return m
big = build_big()
hb = big.fit(X_train, y_train, epochs=300, batch_size=16, validation_split=0.2, verbose=0).history
print("weights:", big.count_params())
```

**Output**

```
weights: 17665
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 2–7** Two hidden layers of 128 neurons. $7 \times 128 + 128 = 1{,}024$, $128 \times 128 + 128 = 16{,}512$ and $128 + 1 = 129$: 17,665 weights and biases.
- **Line 9** 300 epochs with the same validation split.
- **Output** 17,665 weights to learn from 96 scooters: about 184 weights per scooter.

**Predict before running: What will happen?** Will validation loss keep falling for all 300 epochs?

> <font color="red">**🎯 Instructor Note**</font> Expected: no. It is lowest at epoch 18 (0.149) and then climbs to 0.755, while training loss falls to 0.000.

```python
best = int(np.argmin(hb["val_loss"])) + 1
print("lowest validation loss at epoch", best, ":", round(min(hb["val_loss"]), 3))
for e in [1, best, 100, 200, 300]:
    print(f"epoch {e:>3}: loss {hb['loss'][e-1]:.3f}  acc {hb['accuracy'][e-1]:.3f}  |  val_loss {hb['val_loss'][e-1]:.3f}  val_acc {hb['val_accuracy'][e-1]:.3f}")
```

**Output**

```
lowest validation loss at epoch 18 : 0.149
epoch   1: loss 0.673  acc 0.615  |  val_loss 0.619  val_acc 0.792
epoch  18: loss 0.127  acc 0.969  |  val_loss 0.149  val_acc 0.958
epoch 100: loss 0.003  acc 1.000  |  val_loss 0.460  val_acc 0.875
epoch 200: loss 0.001  acc 1.000  |  val_loss 0.644  val_acc 0.833
epoch 300: loss 0.000  acc 1.000  |  val_loss 0.755  val_acc 0.833
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** `np.argmin` finds the position of the smallest validation loss; `+ 1` turns it into an epoch number.
- **Output** Up to epoch 18 both losses fall together. After that, training loss keeps falling to 0.000 and training accuracy reaches 1.000, while validation loss rises five-fold to 0.755.

```python
plt.figure(figsize=(10, 4))
plt.plot(range(1, 301), hb["loss"], label="training loss")
plt.plot(range(1, 301), hb["val_loss"], label="validation loss")
plt.axvline(best, color="grey", linestyle="--", label=f"lowest validation loss (epoch {best})")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Big network: 2 x 128 neurons, 300 epochs")
plt.legend(); plt.grid(alpha=0.3); plt.show()
```

**Output**

<p align="center"><img src="images/02_overfitting_loss.png" alt="Line chart of loss over 300 epochs for the big network. Training loss falls from 0.67 to almost zero by epoch 100 and stays there. Validation loss falls with it to 0.149 at epoch 18, marked by a dashed grey line, then rises steadily to 0.755 at epoch 300" width="900"></p>

> <font color='green'>**Result**</font> The curves split at epoch 18. From there the network gets better at the 96 scooters it trains on and worse at the 24 it does not. That is **overfitting**: memorising the training scooters, including their noise, instead of learning patterns that carry over.

### <font color='green'>Extending it: Measure the signs</font>

> <font color='purple'>**How do we put a number on the warning, and what did it cost on the test scooters?**</font>

```python
for e in [best, 100, 300]:
    print(f"epoch {e:>3}: val_loss - loss = {hb['val_loss'][e-1] - hb['loss'][e-1]:.3f}   acc - val_acc = {hb['accuracy'][e-1] - hb['val_accuracy'][e-1]:.3f}")
print("big network test accuracy:", round(big.evaluate(X_test, y_test, verbose=0)[1], 3))
```

**Output**

```
epoch  18: val_loss - loss = 0.022   acc - val_acc = 0.010
epoch 100: val_loss - loss = 0.456   acc - val_acc = 0.125
epoch 300: val_loss - loss = 0.755   acc - val_acc = 0.167
big network test accuracy: 0.9
```

#### <font color='#c2410c'>Logic Explanation</font>

Three signs of overfitting, all visible in the history:

| Sign | Here |
|:--|:--|
| Validation loss turns upward while training loss keeps falling | Lowest at epoch 18 (0.149), then up to 0.755 |
| The gap between the two losses keeps growing | 0.022 at epoch 18, 0.456 at epoch 100, 0.755 at epoch 300 |
| Training accuracy is perfect but validation accuracy is lower | 1.000 against 0.833 at epoch 300 |

The big network's "100%" was exactly this: its training accuracy. On the test scooters it scored 0.900, no better than the small network, with 17,665 weights instead of 273. This is the same trap you met with very deep decision trees: perfect on the past, no better on the future.

> <font color='green'>**Result**</font> The rising validation loss after epoch 18 is the warning the engineer never looked at.

> <font color='#b45309'>**Common mistake**</font> Watching only training loss. It always falls with more epochs, so it can never show overfitting on its own.

### <font color='purple'>Quiz 3</font>

**Question:** For the big network, training loss falls for all 300 epochs. Which observation is the clearest sign of overfitting?

**Options:**
- A) Validation loss is lowest at epoch 18 (0.149) and then rises to 0.755 while training loss keeps falling
- B) Training loss starts at 0.673 at epoch 1
- C) Validation accuracy at epoch 1 is below 1.000
- D) The network has 17,665 weights

**Correct Answer:** A

**Explanation:**
- **A)** Correct: the two curves move in opposite directions, so the network is fitting the training scooters at the cost of new ones.
- **B)** Wrong: a high starting loss is normal for any untrained network.
- **C)** Wrong: every network starts imperfect; overfitting is about what happens later.
- **D)** Wrong: a large network is a risk, not a sign; the sign must come from the curves.

---

## <font color='blue'>Topic 4: Dropout</font> `25 min`

> <font color='purple'>**The big network memorises. Can we keep its size but stop it leaning on a few memorised paths?**</font>

### <font color='green'>Example: What a Dropout layer does</font>

> <font color='purple'>**What happens to ten neuron outputs, all equal to 1, when they pass through `Dropout(0.5)`?**</font>

**Dropout** switches off a random share of the neurons in a layer at every training update. A different random set goes silent each time. When the network makes predictions, nothing is switched off.

```python
layer = keras.layers.Dropout(0.5, seed=7)
ones = np.ones((1, 10))
print("training:  ", layer(ones, training=True).numpy())
print("predicting:", layer(ones, training=False).numpy())
```

**Output**

```
training:   [[2. 2. 0. 2. 0. 2. 0. 2. 2. 2.]]
predicting: [[1. 1. 1. 1. 1. 1. 1. 1. 1. 1.]]
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** A layer that drops each output with chance 0.5.
- **Line 3** In training, 3 of these 10 outputs became 0 this time. The others were doubled to 2, so the total stays about the same on average: kept outputs are multiplied by $\frac{1}{1 - 0.5} = 2$.
- **Line 4** At prediction time all 10 pass through unchanged.

> <font color='green'>**Result**</font> No neuron can count on any other neuron being present. The network has to spread what it learns over many paths instead of relying on one.

### <font color='green'>Extending it: Retrain the big network with dropout</font>

> <font color='purple'>**Same 2 × 128 network, same 300 epochs, with a Dropout(0.5) after each hidden layer. What changes?**</font>

> <font color="red">**🎯 Instructor Note**</font> Ask first: "Will training accuracy still reach 1.000?" Expected: it gets close (0.990) but stays noisy, because a different half of the neurons is missing at every update.

```python
keras.utils.set_random_seed(42)
drop = keras.Sequential([keras.Input(shape=(7,)),
                         keras.layers.Dense(128, activation="relu"), keras.layers.Dropout(0.5),
                         keras.layers.Dense(128, activation="relu"), keras.layers.Dropout(0.5),
                         keras.layers.Dense(1, activation="sigmoid")])
drop.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
hd = drop.fit(X_train, y_train, epochs=300, batch_size=16, validation_split=0.2, verbose=0).history
for e in [1, 100, 200, 300]:
    print(f"epoch {e:>3}: loss {hd['loss'][e-1]:.3f}  acc {hd['accuracy'][e-1]:.3f}  |  val_loss {hd['val_loss'][e-1]:.3f}  val_acc {hd['val_accuracy'][e-1]:.3f}")
```

**Output**

```
epoch   1: loss 0.658  acc 0.604  |  val_loss 0.650  val_acc 0.667
epoch 100: loss 0.105  acc 0.948  |  val_loss 0.215  val_acc 0.875
epoch 200: loss 0.026  acc 0.990  |  val_loss 0.385  val_acc 0.875
epoch 300: loss 0.020  acc 0.990  |  val_loss 0.572  val_acc 0.875
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 3–4** A `Dropout(0.5)` after each hidden layer. Dropout has no weights; the network still has 17,665.
- **Output** Training loss falls more slowly (0.105 at epoch 100 against 0.003 without dropout). Validation loss at epoch 300 is 0.572 against 0.755, and validation accuracy holds at 0.875 against 0.833.

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, hist, title in zip(axes, [hb, hd], ["Before: no dropout", "After: Dropout(0.5)"]):
    ax.plot(range(1, 301), hist["accuracy"], label="training accuracy")
    ax.plot(range(1, 301), hist["val_accuracy"], label="validation accuracy")
    ax.set_title(title); ax.set_xlabel("Epoch"); ax.legend(loc="lower right"); ax.grid(alpha=0.3)
plt.show()
```

**Output**

<p align="center"><img src="images/03_dropout_accuracy.png" alt="Two accuracy charts over 300 epochs, same vertical scale. Left, no dropout: training accuracy reaches 1.000 by about epoch 25 and stays flat; validation accuracy peaks early, then drops to 0.875 and later to 0.833. Right, with Dropout 0.5: training accuracy climbs more slowly and stays jagged just below 1.000; validation accuracy settles at 0.875, so the gap between the lines is smaller" width="900"></p>

```python
for name, hist in [("no dropout", hb), ("dropout 0.5", hd)]:
    tr, va = np.mean(hist["accuracy"][-50:]), np.mean(hist["val_accuracy"][-50:])
    print(f"{name:12} last 50 epochs: training {tr:.3f}  validation {va:.3f}  gap {tr - va:.3f}")
```

**Output**

```
no dropout   last 50 epochs: training 1.000  validation 0.833  gap 0.167
dropout 0.5  last 50 epochs: training 0.993  validation 0.875  gap 0.118
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** Averages over the last 50 epochs, so one jagged epoch does not decide the comparison.
- **Output** The gap between training and validation accuracy shrinks from 0.167 to 0.118: validation goes up by one scooter (0.042), training comes down slightly.

> <font color='green'>**Result**</font> Dropout narrows the gap. It does not remove it: validation loss still climbs after its lowest point, so the curves still need watching.

> <font color='#b45309'>**Common mistake**</font> Reading the jagged training curve as a broken network. With dropout, training accuracy is measured while half the neurons are switched off, so it is noisy and slightly low by design.

### <font color='purple'>Quiz 4</font>

**Question:** Four neuron outputs `[1, 1, 1, 1]` pass through `Dropout(0.5)` during training. Which output could you see?

**Options:**
- A) `[1, 1, 1, 1]` every time
- B) `[0.5, 0.5, 0.5, 0.5]`
- C) `[0, 0, 0, 0]` every time
- D) `[2, 0, 2, 0]`

**Correct Answer:** D

**Explanation:**
- **A)** Wrong: that is what you see at prediction time, when dropout does nothing.
- **B)** Wrong: dropout does not halve every output; it switches some off completely.
- **C)** Wrong: each output is dropped at random with chance 0.5, so all four vanishing at once is possible but not what happens every time.
- **D)** Correct: two outputs were switched off and the two kept ones were doubled, $1 \times \frac{1}{1 - 0.5} = 2$.

---

## <font color='blue'>Closing: Outcome & Summary</font> `10 min`

Back to the service head's question: "Accurate on which scooters?"

> <font color='purple'>**1. How do we see training as it happens?**</font>

Hold back a validation set and plot `history.history`: loss and accuracy per epoch, training against validation (Topic 1).

> <font color='purple'>**2. What number do we report?**</font>

Test accuracy on the 30 locked-away scooters, measured once: 0.900 for the small network, against 0.533 for never alerting (Topic 2).

> <font color='purple'>**3. Where did the "100%" come from, and does dropout fix it?**</font>

From training accuracy after the validation loss had turned upward at epoch 18 (Topic 3). Dropout narrows the gap (Topic 4). All three networks on the same test scooters:

```python
print("service-needed scooters in the test set:", y_test.sum())
for name, m, hist in [("small 16-8, 80 epochs", model, h), ("big 128-128, 300", big, hb), ("big + dropout 0.5", drop, hd)]:
    p = (m.predict(X_test, verbose=0).ravel() > 0.5).astype(int)
    missed = ((p == 0) & (y_test == 1)).sum()
    print(f"{name:22} train {hist['accuracy'][-1]:.3f}  val {hist['val_accuracy'][-1]:.3f}  test {(p == y_test).mean():.3f}  missed {missed}")
```

**Output**

```
service-needed scooters in the test set: 14
small 16-8, 80 epochs  train 0.958  val 0.875  test 0.900  missed 2
big 128-128, 300       train 1.000  val 0.833  test 0.900  missed 1
big + dropout 0.5      train 0.990  val 0.875  test 0.933  missed 1
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** The three networks from Topics 1, 3 and 4.
- **Lines 3–5** Test accuracy and missed services on the same 30 unseen scooters (Topic 2).

<p align="center"><img src="images/04_outcome.png" alt="Grouped bar chart of training, validation and test accuracy for three networks. Small 16-8 network, 80 epochs: 0.958, 0.875, 0.900. Big 128-128 network, 300 epochs: 1.000, 0.833, 0.900. Big network with Dropout 0.5: 0.990, 0.875, 0.933" width="900"></p>

### <font color='green'>Outcome</font>

| | Small 16-8 | Big 128-128 | Big + Dropout(0.5) |
|:--|:-:|:-:|:-:|
| Training accuracy | 0.958 | 1.000 | 0.990 |
| Validation accuracy | 0.875 | 0.833 | 0.875 |
| Train − validation accuracy gap (average of last 50 epochs) | 0.047 | 0.167 | 0.118 |
| Test accuracy (30 unseen) | 0.900 | 0.900 | 0.933 |
| Missed services (of 14) | 2 | 1 | 1 |

> <font color='green'>**Therefore,**</font> the honest answer to "how accurate?" is about 90% on new scooters, not 100%. The engineer's network memorised its training scooters from epoch 18 onward, which its rising validation loss showed. The dropout network is the best of the three for the alerts: 0.933 on unseen scooters, 1 missed service of 14, and a smaller gap. The trade-off: with 30 test scooters, 0.933 against 0.900 is one scooter, and its validation loss still creeps up late in training, so the team should keep plotting the curves at every retrain.

> <font color="red">**🎯 Instructor Note**</font> Reveal the poll: D. Training accuracy alone cannot tell you; the held-out test set then gave about 90% (B). A is the engineer's mistake from the Problem Statement.

### <font color='green'>Summary</font>

| Learning objective | Takeaway |
|:--|:--|
| Train and monitor with history plots | `fit(..., validation_split=0.2)` returns a History; plot `loss` against `val_loss` and `accuracy` against `val_accuracy` per epoch. |
| Evaluate on a held-out test set | `evaluate` once on data never used in training; read test accuracy as "right on about this share of new cases", give or take one case's worth. |
| Spot overfitting | Validation loss turns upward while training loss keeps falling, and the gap grows; perfect training accuracy is a warning, not a win. |
| Dropout | `Dropout(0.5)` switches off random neurons at each update, so no single path can carry the answer; it narrowed the accuracy gap from 0.167 to 0.118. |
| **Practical value** | When anyone reports a model's accuracy, you can now ask the right question, "on which data?", and read the curves that answer it. |

---

# <font color='red'>Launch the Feedback Poll</font>

> <font color="red">**🎯 Instructor Note**</font> Reminder: launch the feedback poll now to collect learner feedback.
