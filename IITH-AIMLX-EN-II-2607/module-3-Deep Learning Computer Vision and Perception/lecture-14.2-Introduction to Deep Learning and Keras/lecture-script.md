# <font color='#1d4ed8'>Lecture Script: Introduction to Deep Learning and Keras</font>

---

## <font color='blue'>Agenda</font>

The lecture runs as four topics. Each topic ends with a quiz.

| Topic | What we do | Learning objectives covered | Minutes |
|:-:|:--|:--|:-:|
| 1 | See where one formula breaks, and why layers fix it | Understand what makes deep learning more powerful than shallow ML models for complex tasks like image recognition | 25 |
| 2 | Build a 3-hidden-layer network, one layer at a time | build a simple deep neural network layer by layer using Keras in Google Colab | 25 |
| 3 | Train it and watch accuracy climb epoch by epoch | train it on a structured dataset and print the training accuracy after each epoch to watch the model improve | 30 |
| 4 | One hidden layer vs three, and when bigger hurts | Experiment with depth in your Keras model in Google Colab - train a version with one hidden layer and a version with three hidden layers on the same dataset; compare their training accuracy and time; understand the general rule that more layers help learn more complex patterns but also cost more compute and can overfit on small datasets | 30 |
| — | Closing: Outcome & Summary | | 10 |
| | **Total** | | **120** |

> <font color="red">**🎯 Instructor Note**</font> Pace: Topics 3 and 4 carry the session. Let learners type the layers in Topic 2 themselves, but keep its explanation short, since the parts are the ones from the neural network session.

---

## <font color='blue'>Scenario</font>

**The one risk:** an electric car's battery overheating while it charges.

A Tata Power-style fast-charging network can see four readings when a car plugs in:

- **ambient_temp_c**: the air temperature at the charger (18 to 45 °C)
- **charger_kw**: how fast the charger pushes power (7 to 120 kW)
- **battery_age_months**: how old the car's battery is (1 to 72 months)
- **start_charge_pct**: how full the battery is when charging starts (5 to 95%)

If a session looks risky, the charger can slow down to a safer speed. That protects the battery, but every slowed session makes a driver wait longer. The network has 150 past sessions, each marked `overheated` = 1 or 0 by the battery team.

> <font color="red">**🎯 Instructor Note**</font> The company is only the setting; `charging_sessions.csv` (150 rows) is invented for teaching. Outputs came from TensorFlow 2.17 with Keras 3.16 on CPU. Colab's newer TensorFlow shows the same pattern, but accuracies can differ slightly and training times differ on every machine.

---

## <font color='blue'>Problem Statement</font>

The network's current safety check is one formula: a weighted score of the four readings. On sessions it had never seen, it missed 3 of 10 overheating batteries. It also slowed down about half of the fast-charging sessions that carried no other risk, so drivers waited for nothing. An engineer then built the biggest network they could and trained it for 300 epochs. It scored 100% on the past sessions, and the team nearly shipped it.

> <font color='purple'>**Can a deeper network learn the risk combinations that one formula misses, and how deep is deep enough for 150 sessions?**</font>

> <font color="red">**🎯 Instructor Note**</font> Poll: "Which checker would you ship: A) the single formula, B) a network with 1 hidden layer, C) a network with 3 small hidden layers, D) the biggest network, since it scored 100%?" Give learners 30 seconds to respond in chat. Reveal the answer in the Closing.

---

## <font color='blue'>What We Will Use</font>

Everything from the last two sessions (layers, ReLU, sigmoid, loss, gradient descent, `fit`), now stacked deeper, in Google Colab.

| Topic | Tools | In one line |
|:-:|:--|:--|
| 1 | `train_test_split`, `StandardScaler`, `LogisticRegression` | Score the shallow model and find where it fails |
| 2 | `keras.Sequential()`, `model.add`, `Dense(16, activation="relu")` | Stack the network one layer at a time and count its weights |
| 3 | `compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])`, `LambdaCallback`, `evaluate` | Train, print accuracy every epoch, then test on unseen sessions |
| 4 | A `build_and_train` function, `time.perf_counter` | Compare 1 vs 3 hidden layers on accuracy, time and size |

---

## <font color='blue'>How: Walking Through the Charging Check</font>

```mermaid
flowchart LR
    A["Topic 1<br>Shallow vs deep"] --> B["Topic 2<br>Build layer by layer"]
    B --> C["Topic 3<br>Train and watch accuracy"]
    C --> D["Topic 4<br>How deep is enough"]
    D --> E["Closing<br>Which checker ships"]
    style A fill:#2563eb,stroke:#1e3a8a,color:#ffffff
    style B fill:#16a34a,stroke:#14532d,color:#ffffff
    style C fill:#b45309,stroke:#78350f,color:#ffffff
    style D fill:#7c3aed,stroke:#4c1d95,color:#ffffff
    style E fill:#dc2626,stroke:#7f1d1d,color:#ffffff
```

---

## <font color='blue'>Topic 1: Shallow Models vs Deep Learning</font> `25 min`

> <font color='purple'>**The current check is one weighted formula. What exactly can one formula not learn?**</font>

Last session, Keras trained a single neuron to price auto rides by gradient descent. That neuron is a **shallow** model: one weighted sum from inputs to answer. Logistic regression, which you trained in the classification session, is shallow in the same way.

### <font color='green'>Example: Score the shallow model</font>

> <font color='purple'>**How well does logistic regression flag overheating, on sessions it learned from and on sessions it never saw?**</font>

**Predict before running: What will happen?** Will the shallow model be right on more or less than 90% of unseen sessions?

> <font color="red">**🎯 Instructor Note**</font> Expected: less, 76.7%. Most guess about 90%, since it is "just four readings".

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("charging_sessions.csv")
print(df.shape, "overheated:", df["overheated"].sum())
print(df.head(3).to_string())
X, y = df.drop(columns=["session_id", "overheated"]).to_numpy(), df["overheated"].to_numpy()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
```

**Output**

```
(150, 6) overheated: 51
  session_id  ambient_temp_c  charger_kw  battery_age_months  start_charge_pct  overheated
0     CS5001              23          86                  71                12           1
1     CS5002              36          21                   2                45           0
2     CS5003              42          33                   3                30           0
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 5** 150 sessions; 51 overheated (34%).
- **Line 6** Session CS5001 was cool (23 °C) but fast (86 kW) on an old battery (71 months), and it overheated. CS5003 was hot (42 °C) but slow (33 kW), and it did not.
- **Line 8** 120 sessions to learn from, 30 kept aside as unseen, with the same overheating share in both.
- **Lines 9–10** Scale the readings with the training sessions only, as in the preprocessing session.

```python
from sklearn.linear_model import LogisticRegression
shallow = LogisticRegression().fit(X_train, y_train)
print("train:", round(shallow.score(X_train, y_train), 3), " test:", round(shallow.score(X_test, y_test), 3))
print("weights (temp, kW, age, start %):", shallow.coef_.round(2))
```

**Output**

```
train: 0.825  test: 0.767
weights (temp, kW, age, start %): [[ 0.74  1.62  0.56 -0.22]]
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 3** 82.5% right on the sessions it learned from and 76.7% on unseen sessions.
- **Line 4** One weight per reading, added into one score. Charger speed counts most (1.62), heat and age add a little, and start % even counts slightly against overheating.

> <font color='green'>**Result**</font> The shallow model gets about 1 in 4 unseen sessions wrong. Its four weights can only say "more of each reading means more risk", whatever the other readings are.

### <font color='green'>Extending it: Where the shallow model breaks</font>

> <font color='purple'>**Which kind of session confuses it?**</font>

```python
pred = shallow.predict(scaler.transform(X))
fast = (df["charger_kw"] > 60).to_numpy()
risky = ((df["ambient_temp_c"] > 35) | (df["battery_age_months"] > 48) | (df["start_charge_pct"] > 80)).to_numpy()
for name, mask in [("slow charger", ~fast), ("fast, no other risk", fast & ~risky), ("fast + one more risk", fast & risky)]:
    print(f"{name:22} sessions {mask.sum():>3}  overheated {y[mask].mean():.2f}  shallow right {(pred[mask] == y[mask]).mean():.2f}")
```

**Output**

```
slow charger           sessions  74  overheated 0.01  shallow right 0.99
fast, no other risk    sessions  25  overheated 0.04  shallow right 0.52
fast + one more risk   sessions  51  overheated 0.96  shallow right 0.71
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 2–3** Groups the battery team suggested: a charger above 60 kW, and "one more risk" (above 35 °C, older than 48 months, or starting above 80% full).
- **Line 5** For each group: how many sessions, the share that overheated, and the share the shallow model got right.

<p align="center"><img src="images/01_shallow_groups.png" alt="Grouped bar chart for three groups. Slow charger, 74 sessions: 1% overheated, shallow model right 99%. Fast with no other risk, 25 sessions: 4% overheated, shallow model right only 52%. Fast plus one more risk, 51 sessions: 96% overheated, shallow model right 71%" width="900"></p>

> <font color='green'>**Result**</font> Overheating happens when **two things combine**: a fast charger *and* one more risk. Fast alone is almost always safe (4%). One weighted score cannot say "only when both", so it is right on just 52% of the fast-but-safe sessions.

### <font color='green'>Extending it: Why depth helps, from batteries to photos</font>

> <font color='purple'>**What do extra layers add, and why does that matter even more for images?**</font>

#### <font color='#c2410c'>Logic Explanation</font>

| | Shallow model | Deep network |
|:--|:--|:--|
| What it computes | One weighted score of the raw inputs | Layer after layer of new features built from the last layer's outputs |
| Charging sessions | Cannot express "fast **and** hot" | The first hidden layer can learn "fast", "hot", "old"; later layers combine them |
| A phone photo (150,528 pixel values, from the neural networks session) | One weight per pixel: it cannot tell a cat from a cat moved 3 pixels to the left | Early layers find edges, middle layers shapes, late layers whole objects |
| Who designs the features | A person, by hand | The network learns them from the data |

**Deep learning** means using neural networks with several hidden layers, so the network builds its own features, step by step, from the raw inputs. That is why it is so much stronger than shallow models on images, sound and text, where no person can hand-write the features.

> <font color='green'>**Result**</font> Depth lets a network build combinations ("fast and hot") and features (edges, then shapes, then objects) that a single formula cannot.

### <font color='purple'>Quiz 1</font>

**Question:** Why does the shallow model struggle with sessions where overheating needs a fast charger **and** one more risk?

**Options:**
- A) It was trained on too few sessions; with 1,500 it would be right
- B) It adds the readings into one weighted score, so it cannot make one reading matter only when another is also high
- C) Logistic regression cannot use more than two readings
- D) The readings were scaled, which removes the risk information

**Correct Answer:** B

**Explanation:**
- **A)** Wrong: more rows give better weights, but still a single weighted score that cannot express "only when both".
- **B)** Correct: each reading pushes the score the same way whatever the others are; hidden layers can build combinations.
- **C)** Wrong: it used all four readings (it printed four weights).
- **D)** Wrong: scaling changes the units, not the pattern; the shallow model was right on 99% of slow sessions.

---

## <font color='blue'>Topic 2: Building a Deep Network, Layer by Layer</font> `25 min`

> <font color='purple'>**We need hidden layers that can build combinations. How do we stack them in Keras?**</font>

### <font color='green'>Example: Stack the layers</font>

> <font color='purple'>**What does a network with 4 inputs, three hidden layers of 16 neurons and 1 output look like in code?**</font>

**Predict before running: What will happen?** How many weights and biases does the network have?

> <font color="red">**🎯 Instructor Note**</font> Expected: 641. Use the counting rule from the neural networks session: inputs × neurons + neurons, layer by layer.

```python
import keras
keras.utils.set_random_seed(42)
model = keras.Sequential()
model.add(keras.Input(shape=(4,)))
model.add(keras.layers.Dense(16, activation="relu"))
model.add(keras.layers.Dense(16, activation="relu"))
model.add(keras.layers.Dense(16, activation="relu"))
model.add(keras.layers.Dense(1, activation="sigmoid"))
print([layer.count_params() for layer in model.layers], model.count_params())
```

**Output**

```
[80, 272, 272, 17] 641
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 3** An empty stack of layers.
- **Line 4** The input layer: 4 readings per session.
- **Lines 5–7** Three hidden layers of 16 neurons. **Dense** means each neuron is linked to every neuron in the layer before. ReLU is the activation, as in the neural networks session.
- **Line 8** The output layer: 1 neuron with sigmoid, giving a 0 to 1 overheating score.
- **Line 9** $4 \times 16 + 16 = 80$, $16 \times 16 + 16 = 272$ twice, and $16 \times 1 + 1 = 17$: 641 in total.

<p align="center"><img src="images/02_network_diagram.png" alt="Diagram of the network: an input layer of 4 blue neurons (temperature, charger kW, battery age, start percent), three green hidden layers of 16 neurons each with ReLU (6 of 16 drawn), and 1 purple output neuron with sigmoid; labels between layers read 4 times 16 plus 16 equals 80, 16 times 16 plus 16 equals 272 twice, and 16 times 1 plus 1 equals 17, for 641 weights and biases in total" width="900"></p>

> <font color='green'>**Result**</font> A deep network is the same building blocks, stacked: input, hidden layers with ReLU, an output with sigmoid. It has 641 weights for gradient descent to learn.

### <font color='green'>Extending it: Choose the loss and the optimizer</font>

> <font color='purple'>**Last session the loss was MSE and the optimizer was SGD. What changes for a yes/no answer?**</font>

```python
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
print(model.optimizer.learning_rate.numpy().round(4), model.loss)
```

**Output**

```
0.001 binary_crossentropy
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1, `loss`** **Binary cross-entropy** is the usual loss for yes/no answers. It is small when the model gives overheated sessions a high score and safe sessions a low one. It grows sharply when the model is confidently wrong.
- **Line 1, `optimizer`** **Adam** is gradient descent that adjusts the step size for each weight as it trains. That makes the learning rate much less fiddly than last session.
- **Line 1, `metrics`** Accuracy is reported for us to read; training still pushes down the loss.
- **Line 2** Adam starts from a learning rate of 0.001.

> <font color='green'>**Result**</font> `compile` fixes how the network is judged (the loss), how it learns (the optimizer) and what we watch (accuracy).

> <font color='#b45309'>**Common mistake**</font> Using `loss="mse"` with a sigmoid output for a yes/no target. It runs, but binary cross-entropy is the standard choice and punishes confident mistakes far more.

### <font color='purple'>Quiz 2</font>

**Question:** A network takes 6 readings, has two hidden layers of 8 neurons and 1 output neuron. How many weights and biases does it have?

**Options:**
- A) 120
- B) 23
- C) 143
- D) 137

**Correct Answer:** D

**Explanation:**
- **A)** Wrong: $48 + 64 + 8 = 120$ counts the weights but forgets the 17 biases.
- **B)** Wrong: $6 + 8 + 8 + 1 = 23$ counts neurons, not connections.
- **C)** Wrong: that adds a bias to each of the 6 inputs; the input layer has no biases.
- **D)** Correct: $(6 \times 8 + 8) + (8 \times 8 + 8) + (8 \times 1 + 1) = 56 + 72 + 9 = 137$.

---

## <font color='blue'>Topic 3: Training and Watching Accuracy Grow</font> `30 min`

> <font color='purple'>**The network is built and compiled. Does it actually learn the combinations, and can we watch it happen?**</font>

### <font color='green'>Example: Print training accuracy after every epoch</font>

> <font color='purple'>**How does training accuracy change over 60 epochs?**</font>

**Predict before running: What will happen?** Where will training accuracy start at epoch 1, and will it pass the shallow model's 0.825?

> <font color="red">**🎯 Instructor Note**</font> Expected: it starts near a coin toss (0.55), passes 0.825 around epoch 24 and ends at 0.917. Point out the small dips (epoch 13, epoch 38).

```python
show = keras.callbacks.LambdaCallback(
    on_epoch_end=lambda epoch, logs: print(f"{epoch + 1:>2}: {logs['accuracy']:.3f}", end="\n" if (epoch + 1) % 6 == 0 else "   "))
history = model.fit(X_train, y_train, epochs=60, batch_size=16, verbose=0, callbacks=[show])
```

**Output**

```
 1: 0.550    2: 0.625    3: 0.675    4: 0.700    5: 0.708    6: 0.717
 7: 0.733    8: 0.767    9: 0.767   10: 0.775   11: 0.792   12: 0.800
13: 0.783   14: 0.792   15: 0.808   16: 0.808   17: 0.800   18: 0.800
19: 0.800   20: 0.808   21: 0.817   22: 0.817   23: 0.825   24: 0.850
25: 0.858   26: 0.858   27: 0.867   28: 0.867   29: 0.867   30: 0.875
31: 0.883   32: 0.892   33: 0.892   34: 0.892   35: 0.892   36: 0.892
37: 0.892   38: 0.883   39: 0.883   40: 0.892   41: 0.892   42: 0.892
43: 0.900   44: 0.900   45: 0.908   46: 0.908   47: 0.908   48: 0.908
49: 0.908   50: 0.908   51: 0.917   52: 0.917   53: 0.917   54: 0.917
55: 0.917   56: 0.917   57: 0.917   58: 0.917   59: 0.917   60: 0.917
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 1–2** A **LambdaCallback** runs a small function at the end of every epoch. Here it prints the epoch number and the training accuracy, six to a line.
- **Line 3** 60 epochs, batches of 16: $\lceil 120 / 16 \rceil = 8$ updates per epoch, 480 in all.
- **Output** Accuracy climbs from 0.550 to 0.917. It passes the shallow model's 0.825 at epoch 24, with small dips along the way (0.800 → 0.783 at epoch 13).

<p align="center"><img src="images/03_accuracy_per_epoch.png" alt="Line chart of training accuracy per epoch for the 3-hidden-layer network: it rises from 0.550 at epoch 1 to 0.917 at epoch 60, crossing a dashed line marking the shallow model's training accuracy of 0.825 at about epoch 24" width="900"></p>

> <font color='green'>**Result**</font> The deep network keeps improving where the shallow model stopped: 0.917 on the training sessions against 0.825.

### <font color='green'>Extending it: Check unseen sessions, then ask about new ones</font>

> <font color='purple'>**Training accuracy can flatter. How does it do on the 30 sessions it never saw, and what does it say about three new plug-ins?**</font>

> <font color="red">**🎯 Instructor Note**</font> Ask learners to guess each new session's score before running: hot and fast, hot but slow, old and fast.

```python
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print("test accuracy:", round(acc, 3))
new = scaler.transform([[40, 100, 12, 30], [40, 22, 12, 30], [25, 100, 60, 30]])
print(model.predict(new, verbose=0).round(3).ravel())
```

**Output**

```
test accuracy: 0.933
[0.858 0.005 0.797]
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** `evaluate` scores the 30 held-out sessions: 0.933, 28 of 30 right.
- **Line 3** Three new sessions, scaled with the same scaler: 40 °C on a 100 kW charger; 40 °C on a 22 kW charger; 25 °C on a 100 kW charger with a 60-month battery.
- **Line 4** Scores 0.858, 0.005 and 0.797. Heat alone (slow charger) is safe; heat or age **with** a fast charger is risky.

> <font color='green'>**Result**</font> The network learned the combination the shallow model could not: 93.3% right on unseen sessions, against 76.7%.

> <font color='#b45309'>**Common mistake**</font> Passing raw readings to `predict`. The network was trained on scaled readings, so new sessions must go through the same `scaler.transform` first.

### <font color='purple'>Quiz 3</font>

**Question:** At epoch 13 the printed training accuracy fell from 0.800 to 0.783. What does that tell you?

**Options:**
- A) Two more of the 120 training sessions were misclassified that epoch; small dips are normal while the trend rises
- B) The network is broken and training should be stopped
- C) Accuracy on the unseen test sessions dropped
- D) The learning rate has become zero

**Correct Answer:** A

**Explanation:**
- **A)** Correct: $0.800 - 0.783 = 0.017 = 2/120$. Each update moves the weights a little, so a few sessions can flip either way; by epoch 15 it was back up to 0.808.
- **B)** Wrong: it reached 0.917 by epoch 51, so one dip says nothing about the trend.
- **C)** Wrong: the callback prints training accuracy; the test sessions are not touched during `fit`.
- **D)** Wrong: with a zero learning rate the weights would stop changing, and accuracy would not change at all.

---

## <font color='blue'>Topic 4: How Deep Is Deep Enough?</font> `30 min`

> <font color='purple'>**Three hidden layers worked. Would one have done? And if three is good, is a much bigger network better?**</font>

### <font color='green'>Example: One hidden layer vs three</font>

> <font color='purple'>**On the same sessions and the same 60 epochs, how do 1 and 3 hidden layers compare on accuracy, time and size?**</font>

A small function builds and trains any depth, so the only thing that changes is the number of hidden layers.

```python
import time
def build_and_train(hidden_layers, units=16, epochs=60):
    keras.utils.set_random_seed(42)
    m = keras.Sequential([keras.Input(shape=(4,))] + [keras.layers.Dense(units, activation="relu") for _ in range(hidden_layers)] + [keras.layers.Dense(1, activation="sigmoid")])
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    start = time.perf_counter()
    h = m.fit(X_train, y_train, epochs=epochs, batch_size=16, verbose=0)
    seconds = time.perf_counter() - start
    return h.history["accuracy"], m.evaluate(X_test, y_test, verbose=0)[1], seconds, m
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 4** The same stack as Topic 2, written as a list: input, `hidden_layers` copies of `Dense(units, relu)`, then the sigmoid output.
- **Lines 6–8** Time only the training.
- **Line 9** Returns training accuracy per epoch, test accuracy, seconds and the model.

**Predict before running: What will happen?** Will 3 hidden layers take about 3 times as long to train as 1?

> <font color="red">**🎯 Instructor Note**</font> Most say yes. On 120 rows, the time barely changes: Keras's fixed work per batch dominates. Times differ on every machine, so learners' seconds will not match.

```python
runs = {n: build_and_train(n) for n in [1, 3]}
for n, (acc, test_acc, secs, m) in runs.items():
    print(f"{n} hidden layer(s): weights {m.count_params():>4}  train acc {acc[-1]:.3f}  test acc {test_acc:.3f}  time {secs:.1f} s")
```

**Output**

```
1 hidden layer(s): weights   97  train acc 0.883  test acc 0.867  time 3.7 s
3 hidden layer(s): weights  641  train acc 0.917  test acc 0.933  time 4.1 s
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** Trains both networks with the same seed, data and epochs.
- **Output, weights** 97 against 641: three hidden layers hold 6.6 times as many weights.
- **Output, accuracy** 3 layers reach 0.917 training and 0.933 test accuracy, against 0.883 and 0.867.
- **Output, time** 3.7 s against 4.1 s. On 120 rows the extra weights cost little time, but every prediction does 6.6 times as many multiplications. On millions of rows, that turns into hours.

```python
import matplotlib.pyplot as plt
plt.figure(figsize=(9, 4))
for n, (acc, test_acc, secs, m) in runs.items():
    plt.plot(range(1, 61), acc, label=f"{n} hidden layer(s)")
plt.xlabel("Epoch"); plt.ylabel("Training accuracy"); plt.legend(); plt.grid(True, alpha=0.3)
plt.show()
```

**Output**

<p align="center"><img src="images/04_one_vs_three.png" alt="Line chart of training accuracy over 60 epochs for 1 and 3 hidden layers; both start between 0.5 and 0.6; the 3-layer line climbs higher in the second half and ends at 0.917, while the 1-layer line ends at 0.883" width="900"></p>

> <font color='green'>**Result**</font> In the same 60 epochs, 3 hidden layers learn the combinations better than 1, on training and on unseen sessions. The cost is 6.6 times the weights.

### <font color='green'>Extending it: When bigger is worse</font>

> <font color='purple'>**If 3 layers of 16 beat 1, will 3 layers of 64, trained 5 times longer, beat both?**</font>

> <font color="red">**🎯 Instructor Note**</font> Poll the room: "better, same or worse on the unseen sessions?" Expected: training accuracy 1.000, test accuracy lower than the 3 × 16 network.

```python
acc, test_acc, secs, big = build_and_train(3, units=64, epochs=300)
print(f"3 x 64 neurons, 300 epochs: weights {big.count_params()}  train acc {acc[-1]:.3f}  test acc {test_acc:.3f}  time {secs:.1f} s")
```

**Output**

```
3 x 64 neurons, 300 epochs: weights 8705  train acc 1.000  test acc 0.900  time 17.1 s
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** The same 3 hidden layers, 4 times as wide, trained for 300 epochs.
- **Output** 8,705 weights for 120 training sessions: more weights than sessions. It gets every training session right, but its test accuracy (0.900) falls below the smaller network's 0.933, and training took about 4 times as long.

#### <font color='#c2410c'>Logic Explanation</font>

With 8,705 weights and only 120 sessions, the network has room to memorise each session, including the few the battery team marked against the usual pattern. That is **overfitting**, the same trap you met with very deep decision trees: perfect on the past, worse on the future.

> <font color='green'>**Result**</font> More layers help learn complex patterns, but they cost compute and, on a small dataset, they can memorise instead of learn. Judge every network on unseen data.

### <font color='purple'>Quiz 4</font>

**Question:** Network P (3 × 16, 60 epochs) scores 0.917 training and 0.933 test accuracy. Network Q (3 × 64, 300 epochs) scores 1.000 training and 0.900 test accuracy. Which should the charging network ship?

**Options:**
- A) Q, because it is perfect on the training sessions
- B) Q, because more weights always learn more
- C) P, because it is more accurate on unseen sessions; Q has memorised its training data
- D) Neither can be judged without more training epochs

**Correct Answer:** C

**Explanation:**
- **A)** Wrong: 100% on sessions it has already seen is the classic sign of overfitting, not of a better model.
- **B)** Wrong: with 8,705 weights and 120 sessions, the extra capacity went into memorising.
- **C)** Correct: what matters is new plug-ins, and P is right on 28 of 30 unseen sessions against Q's 27, with 13 times fewer weights.
- **D)** Wrong: both are already trained and judged on the same 30 unseen sessions; more epochs would push Q's memorising further.

---

## <font color='blue'>Closing: Outcome & Summary</font> `10 min`

Back to the charging network's two failed checkers.

> <font color='purple'>**1. Why did the single formula fail?**</font>

It is shallow: one weighted score cannot say "fast **and** one more risk" (Topic 1).

> <font color='purple'>**2. What does a deep network add, and how do we build and train it?**</font>

Hidden layers that build combinations, stacked one `add` at a time (Topic 2), trained with Adam and binary cross-entropy while we watch accuracy rise each epoch (Topic 3).

> <font color='purple'>**3. How deep is deep enough, measured by overheats caught on unseen sessions?**</font>

```python
caught = lambda p: int(((p > 0.5).ravel() & (y_test == 1)).sum())
rows = [("Shallow (logistic regression)", shallow.score(X_test, y_test), caught(shallow.predict(X_test)))]
for name, (acc_n, test_n, secs_n, m) in [("1 hidden layer x 16", runs[1]), ("3 hidden layers x 16", runs[3]), ("3 hidden layers x 64", (acc, test_acc, secs, big))]:
    rows.append((name, test_n, caught(m.predict(X_test, verbose=0))))
print("overheated sessions in test set:", y_test.sum())
for name, test_n, c in rows:
    print(f"{name:30} test acc {test_n:.3f}  overheats caught {c}")
```

**Output**

```
overheated sessions in test set: 10
Shallow (logistic regression)  test acc 0.767  overheats caught 7
1 hidden layer x 16            test acc 0.867  overheats caught 9
3 hidden layers x 16           test acc 0.933  overheats caught 10
3 hidden layers x 64           test acc 0.900  overheats caught 9
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** Counts the overheating sessions a model flags (score above 0.5).
- **Lines 2–4** The shallow model (Topic 1), and the 1-layer, 3-layer and oversized networks (Topics 3 and 4), all scored on the same 30 unseen sessions.

<p align="center"><img src="images/05_outcome.png" alt="Grouped bar chart of training and test accuracy for four models: shallow logistic regression 0.825 and 0.767; 1 hidden layer of 16, 0.883 and 0.867; 3 hidden layers of 16, 0.917 and 0.933; 3 hidden layers of 64 trained 300 epochs, 1.000 and 0.900" width="900"></p>

### <font color='green'>Outcome</font>

| On 30 unseen sessions | Shallow | 1 hidden layer × 16 | 3 hidden layers × 16 | 3 hidden layers × 64 |
|:--|:-:|:-:|:-:|:-:|
| Test accuracy | 0.767 | 0.867 | 0.933 | 0.900 |
| Overheats caught (of 10) | 7 | 9 | 10 | 9 |
| Weights | 5 | 97 | 641 | 8,705 |
| Training accuracy | 0.825 | 0.883 | 0.917 | 1.000 |

> <font color='green'>**Therefore,**</font> the charging network should ship the deep network with 3 hidden layers of 16: it catches all 10 overheating sessions in the unseen set and is right on 93.3% of them, against 7 caught and 76.7% for the single formula. The biggest network is not the answer: its perfect training score came from memorising. With only 30 test sessions the gap between 0.933 and 0.900 is one session, so the team should confirm the choice on next month's plug-ins.

> <font color="red">**🎯 Instructor Note**</font> Reveal the poll: C, 3 small hidden layers. D is the engineer's trap from the Problem Statement; B is a fair runner-up but misses 1 of 10 overheats.

### <font color='green'>Summary</font>

| Learning objective | Takeaway |
|:--|:--|
| Why deep beats shallow | One weighted score cannot express combinations; hidden layers build features (here "fast and hot", in photos edges, then shapes, then objects). |
| Build layer by layer | `Sequential()`, then `add(Input)`, `add(Dense(..., relu))` per hidden layer, `add(Dense(1, sigmoid))`; count weights as inputs × neurons + neurons. |
| Train and watch accuracy | `compile` with Adam and binary cross-entropy; a `LambdaCallback` prints accuracy each epoch; `evaluate` on unseen data. |
| 1 vs 3 hidden layers | Deeper learned the combinations better in the same epochs; it costs more weights and compute; far too big memorises a small dataset. |
| **Practical value** | You can now build, train and size a Keras network for any table of readings, and defend the depth you chose with unseen-data accuracy. |

---

# <font color='red'>Launch the Feedback Poll</font>

> <font color="red">**🎯 Instructor Note**</font> Reminder: launch the feedback poll now to collect learner feedback.
