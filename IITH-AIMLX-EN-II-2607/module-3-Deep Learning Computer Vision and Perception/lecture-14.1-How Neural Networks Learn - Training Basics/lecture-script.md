# <font color='#1d4ed8'>Lecture Script: How Neural Networks Learn - Training Basics</font>

---

## <font color='blue'>Agenda</font>

The lecture runs as four topics. Each topic ends with a quiz.

| Topic | What we do | Learning objectives covered | Minutes |
|:-:|:--|:--|:-:|
| 1 | Score two fare rules with one number | Understand in simple terms what a loss function measures and why we want to reduce it during training | 25 |
| 2 | Walk one weight downhill by hand | see how gradient descent adjusts the model's weights step by step to improve its predictions | 30 |
| 3 | Let Keras run the same loop | run a minimal neural network training loop in Google Colab using Keras and observe the loss decreasing across training steps | 25 |
| 4 | Train twice: learning rate 0.1 and 0.001 | Train the same Keras model twice in Google Colab - once with a high learning rate (0.1) and once with a low one (0.001) - and plot the training loss for both; observe how a high rate causes the loss to jump around and a low one barely moves per step; understand why choosing the learning rate is one of the most important decisions when training a neural network | 30 |
| — | Closing: Outcome & Summary | | 10 |
| | **Total** | | **120** |

> <font color="red">**🎯 Instructor Note**</font> Pace: Topic 2 is the heart of the session; let learners do the first update by hand before running the loop. Keep Topic 3 brisk, since Keras only automates what Topic 2 did.

---

## <font color='blue'>Scenario</font>

An Ola-style app books auto-rickshaw rides and shows the fare **before** the rider confirms. The pricing team wants a model to learn that fare from past rides, and retrains it every night.

| | Before: last month | After: this month's goal |
|:--|:--|:--|
| Who sets the fare rule | An analyst picks a base fare and a per-km rate by eye | A one-neuron network learns both numbers from 120 past rides |
| How "good" is measured | "It looks about right" | One number, the loss, that training pushes down |
| What changes each night | Nothing, until someone complains | The weights, nudged by gradient descent |

Each ride has its `distance_km`, a `night` flag (3 late-night rides with a 1.5× charge) and the `fare` in rupees. Rides run from 0.5 km to 4.5 km, with a minimum fare of ₹35.

> <font color="red">**🎯 Instructor Note**</font> The company is only the setting; `auto_rides.csv` (120 rows) is invented for teaching. Outputs below came from TensorFlow 2.17 with Keras 3.16 on CPU. Colab's newer TensorFlow gives the same pattern, but Keras numbers may differ in the later decimals.

---

## <font color='blue'>Problem Statement</font>

The pricing team retrained its fare model every night with a learning rate of 0.1, copied from another project. The per-km rate it ended with changed on every retrain, anywhere from ₹12.7 to ₹17.8. Riders saw the same 3 km trip quoted at different prices on different days and complained. So the team switched to 0.001. The quotes stopped jumping, but the model now charged ₹19.66 for a 0.5 km trip. That is below the ₹35 minimum, and drivers started refusing short rides.

> <font color='purple'>**How does a network learn its weights from past rides, and how do we pick a learning rate so it learns steadily and fully?**</font>

> <font color="red">**🎯 Instructor Note**</font> Poll: "Which learning rate would you use: A) 0.1, B) 0.01, C) 0.001, D) it does not matter if you train long enough?" Give learners 30 seconds to respond in chat. Reveal the answer in the Closing.

---

## <font color='blue'>What We Will Use</font>

Last session you built networks with hand-picked weights. Today the network finds its own weights, using NumPy first and then Keras in Google Colab.

| Topic | Tools | In one line |
|:-:|:--|:--|
| 1 | NumPy, mean squared error (MSE) | Turn every fare mistake into one score: the loss |
| 2 | A slope function and the update $w \leftarrow w - \eta \times \text{slope}$ | Move the weight downhill, a little at a time |
| 3 | `keras.Sequential`, `Dense(1)`, `compile`, `fit`, `history` | Let Keras run the same loop for every weight |
| 4 | `keras.optimizers.SGD(learning_rate=...)`, a callback, Matplotlib | Compare learning rates 0.1 and 0.001 step by step |

---

## <font color='blue'>How: Walking Through the Fare Model</font>

```mermaid
flowchart LR
    A["Topic 1<br>Loss: how wrong?"] --> B["Topic 2<br>Gradient descent"]
    B --> C["Topic 3<br>Keras training loop"]
    C --> D["Topic 4<br>Learning rate"]
    D --> E["Closing<br>Which rate ships"]
    style A fill:#2563eb,stroke:#1e3a8a,color:#ffffff
    style B fill:#16a34a,stroke:#14532d,color:#ffffff
    style C fill:#b45309,stroke:#78350f,color:#ffffff
    style D fill:#7c3aed,stroke:#4c1d95,color:#ffffff
    style E fill:#dc2626,stroke:#7f1d1d,color:#ffffff
```

---

## <font color='blue'>Topic 1: Measuring How Wrong a Model Is</font> `25 min`

> <font color='purple'>**Before a network can improve, it needs to know how wrong it is. How do we squeeze 120 fare mistakes into one number?**</font>

Last session, the photo checker's weights were chosen by hand. A real network starts with random weights and fixes them itself, and to do that it needs a score to improve. In the regression evaluation session you measured errors with MAE. Today's score is its close cousin.

### <font color='green'>Example: Score two fare rules</font>

> <font color='purple'>**Rule A charges ₹20 + ₹10 per km. Rule B charges ₹25 + ₹15 per km. Which one is less wrong, and by how much?**</font>

A **loss function** turns all of a model's mistakes into one number. Lower is better. For numbers like fares, the usual choice is the **mean squared error**:

$$\boxed{\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}\left(y_i - \hat{y}_i\right)^2}$$

Here $y_i$ is the real fare of ride $i$, $\hat{y}_i$ is the model's guess and $n = 120$ rides.

**Predict before running: What will happen?** Which rule has the lower loss, and is the gap small or huge?

> <font color="red">**🎯 Instructor Note**</font> Expected: Rule B, by a lot (about 15 times lower). Common wrong guess: "close, since both lines rise with distance".

```python
import pandas as pd
import numpy as np
df = pd.read_csv("auto_rides.csv")
print(df.shape)
print(df.head(3))
print(df["fare"].describe().round(1))
x, y = df["distance_km"].to_numpy(), df["fare"].to_numpy()
```

**Output**

```
(120, 4)
  ride_id  distance_km  night  fare
0  AR3001          1.3      0    47
1  AR3002          1.0      0    42
2  AR3003          4.3      0    90
count    120.0
mean      63.0
std       17.8
min       35.0
25%       46.8
50%       65.0
75%       78.2
max      101.0
Name: fare, dtype: float64
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 3–5** 120 rides; the first one is 1.3 km for ₹47.
- **Line 6** Fares run from ₹35 (the minimum fare) to ₹101, with an average of ₹63.
- **Line 7** Distance is the input `x`; fare is the target `y`.

```python
for name, base, per_km in [("Rule A", 20, 10), ("Rule B", 25, 15)]:
    guess = base + per_km * x
    errors = y - guess
    print(name, "first 3 errors:", errors[:3].round(1))
    print(name, "loss (MSE):", round((errors ** 2).mean(), 1))
```

**Output**

```
Rule A first 3 errors: [14. 12. 27.]
Rule A loss (MSE): 386.2
Rule B first 3 errors: [2.5 2.  0.5]
Rule B loss (MSE): 25.4
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** Each rule's guess for all 120 rides at once.
- **Line 3** Error = real fare minus guess. For the first ride, Rule A guesses $20 + 10 \times 1.3 = 33$, so the error is $47 - 33 = 14$.
- **Line 5** Square every error, then average. Rule A scores 386.2 and Rule B scores 25.4.

<p align="center"><img src="images/01_fare_rules.png" alt="Scatter plot of 120 auto rides, distance 0.5 to 4.5 km on the x-axis and fare 35 to 101 rupees on the y-axis, rising in a straight band; three late-night rides sit well above the band; Rule A's line (loss 386.2) runs below most points, Rule B's line (loss 25.4) runs through the middle of them" width="900"></p>

> <font color='green'>**Result**</font> One number tells us Rule B fits the rides far better. **Training** a network means changing its weights to push this number down.

### <font color='green'>Extending it: Why square the errors?</font>

> <font color='purple'>**MAE also measures error. Why do networks usually train on squared errors, and what does squaring do to the three late-night rides?**</font>

> <font color="red">**🎯 Instructor Note**</font> Ask: "3 rides out of 120 are late-night. Guess their share of Rule B's total squared error." Most guess about 3%.

```python
errors = y - (25 + 15 * x)
print("MAE:", round(np.abs(errors).mean(), 1), " MSE:", round((errors ** 2).mean(), 1))
night = df["night"] == 1
print("night rides:", night.sum(), "of", len(df))
print("their share of the squared error:", round((errors[night] ** 2).sum() / (errors ** 2).sum(), 2))
```

**Output**

```
MAE: 3.5  MSE: 25.4
night rides: 3 of 120
their share of the squared error: 0.45
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** Rule B is off by ₹3.5 on an average ride; its squared-error loss is 25.4 (in ₹²).
- **Line 5** The 3 late-night rides, 2.5% of the data, cause 45% of the squared error.

#### <font color='#c2410c'>Logic Explanation</font>

Squaring does two things. A ₹20 miss counts 400 while a ₹2 miss counts only 4, so big mistakes get fixed first. And the squared curve is smooth, with a clear slope everywhere, which Topic 2 relies on.

> <font color='green'>**Result**</font> MSE punishes large misses hard. That is why the three late-night rides pull on it so strongly.

> <font color='#b45309'>**Common mistake**</font> Reading a loss of 25.4 as "₹25.4 off". MSE is in squared rupees; the typical miss is closer to the MAE of ₹3.5.

### <font color='purple'>Quiz 1</font>

**Question:** A fare model is off by ₹2, −₹4 and ₹6 on three rides. What is its MSE loss on these rides?

**Options:**
- A) 1.33
- B) 4.0
- C) 18.67
- D) 56

**Correct Answer:** C

**Explanation:**
- **A)** Wrong: $(2 - 4 + 6) / 3 = 1.33$ averages the raw errors, so misses in opposite directions cancel.
- **B)** Wrong: $(2 + 4 + 6) / 3 = 4$ is the MAE, not the MSE.
- **C)** Correct: $(4 + 16 + 36) / 3 = 56 / 3 = 18.67$.
- **D)** Wrong: 56 is the sum of the squares; it was not divided by 3.

---

## <font color='blue'>Topic 2: Gradient Descent, One Weight at a Time</font> `30 min`

> <font color='purple'>**Rule B scored 25.4. If we did not know "15 per km", how would a network find a good per-km weight on its own?**</font>

### <font color='green'>Example: The loss for every possible weight</font>

> <font color='purple'>**If we fix the base fare at ₹25 and try different per-km weights, what does the loss look like?**</font>

**Predict before running: What will happen?** At a per-km weight of 0, is the loss high or low? And at 25?

> <font color="red">**🎯 Instructor Note**</font> Expected: both high, with the lowest loss near 15. The loss falls, then rises again: a valley.

```python
def loss(w):
    return ((y - (25 + w * x)) ** 2).mean()
for w in [0, 5, 10, 15, 20, 25]:
    print(w, round(loss(w), 1))
```

**Output**

```
0 1759.3
5 807.3
10 229.3
15 25.4
20 195.6
25 739.9
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 1–2** The loss as a function of one weight $w$, the rupees per km. The base stays at ₹25.
- **Output** The loss falls from 1,759.3 to 25.4 at $w = 15$, then climbs again.

> <font color='green'>**Result**</font> The loss traces a valley. Learning means walking down into it.

### <font color='green'>Extending it: Which way is downhill? The slope</font>

> <font color='purple'>**Standing at one weight, how do we know whether to go up or down, and how far?**</font>

The **slope** (also called the **gradient**) says how fast the loss changes when the weight grows a little. For MSE it has a formula:

$$\frac{d\,\text{Loss}}{dw} = -\frac{2}{n}\sum_{i=1}^{n} x_i\left(y_i - (25 + w\,x_i)\right)$$

You can also measure it without the formula: nudge $w$ by 0.001 and see how much the loss moves.

```python
def slope(w):
    return (-2 * x * (y - (25 + w * x))).mean()
for w in [10, 15, 20]:
    nudge = (loss(w + 0.001) - loss(w)) / 0.001
    print(w, "slope by formula:", round(slope(w), 2), " by nudging:", round(nudge, 2))
```

**Output**

```
10 slope by formula: -78.18  by nudging: -78.18
15 slope by formula: -3.37  by nudging: -3.36
20 slope by formula: 71.45  by nudging: 71.46
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 1–2** The formula above, written in NumPy.
- **Line 4** Rise over run: the change in loss divided by the 0.001 nudge.
- **Output** Both ways agree. At $w = 10$ the slope is negative (the loss falls as $w$ grows), at 20 it is positive, and near 15 it is almost flat.

> <font color='green'>**Result**</font> The slope's **sign** says which way is uphill, and its **size** says how steep the ground is. To go downhill, move against the slope.

### <font color='green'>Extending it: Walk downhill, update by update</font>

> <font color='purple'>**Start at a per-km weight of 0. If every update moves against the slope, where do we end up?**</font>

**Gradient descent** repeats one rule:

$$\boxed{w_{\text{new}} = w - \eta \times \text{slope}(w)}$$

The **learning rate** $\eta$ (eta) sets how big each move is. Here $\eta = 0.05$.

> <font color="red">**🎯 Instructor Note**</font> Before running, ask learners to work out the first move by hand: slope(0) is −227.8, so $w = 0 - 0.05 \times (-227.8) = 11.39$.

```python
w, lr = 0.0, 0.05
for step in range(1, 9):
    w = w - lr * slope(w)
    print(step, round(w, 2), round(loss(w), 1))
```

**Output**

```
1 11.39 135.0
2 14.26 32.0
3 14.98 25.5
4 15.16 25.1
5 15.21 25.1
6 15.22 25.1
7 15.22 25.1
8 15.22 25.1
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** Start knowing nothing ($w = 0$), with learning rate 0.05.
- **Line 3** The whole of gradient descent: move against the slope, scaled by the learning rate.
- **Output** The loss drops from 1,759.3 to 25.1 in 4 updates. The moves shrink (+11.39, +2.87, +0.72 …) because the slope flattens near the bottom. The weight settles at 15.22.

<p align="center"><img src="images/02_gradient_descent.png" alt="U-shaped loss curve over per-km weights from 0 to 28, lowest near 15; orange dots mark gradient descent starting at weight 0 with loss 1759, then step 1 at 11.39, step 2 at 14.26 and step 3 near 15, each move shorter than the last" width="900"></p>

> <font color='green'>**Result**</font> With no hand-picking, the weight walked from 0 to ₹15.22 per km. With the base fixed at ₹25, that is the lowest loss possible.

> <font color='#b45309'>**Common mistake**</font> Adding the slope instead of subtracting it. That walks uphill, and the loss grows with every update.

### <font color='purple'>Quiz 2</font>

**Question:** At $w = 20$ the slope is $71.45$. With learning rate $0.05$, what is the next weight?

**Options:**
- A) 23.57
- B) 16.43
- C) 19.95
- D) 71.45

**Correct Answer:** B

**Explanation:**
- **A)** Wrong: $20 + 3.57$ adds the move, so it walks uphill.
- **B)** Correct: $20 - 0.05 \times 71.45 = 20 - 3.57 = 16.43$, moving toward the bottom near 15.
- **C)** Wrong: $20 - 0.05$ moves by the learning rate alone and ignores the slope.
- **D)** Wrong: that is the slope itself, not a weight.

---

## <font color='blue'>Topic 3: The Same Loop in Keras</font> `25 min`

> <font color='purple'>**We found one weight by hand. A real network has thousands. How does Keras run the same loop for all of them?**</font>

### <font color='green'>Example: Train a one-neuron network</font>

> <font color='purple'>**If Keras learns both the base fare and the per-km rate, does its loss fall the same way?**</font>

The model is one neuron with no activation: $\text{fare} = b + w \times \text{distance}$, the same building block as last session. Keras learns $w$ and $b$ together. Each training **step** uses a **batch** of 8 rides. One **epoch** is one full pass through all 120 rides, which is 15 steps.

**Predict before running: What will happen?** Will the loss after the first epoch be above or below Rule B's 25.4?

> <font color="red">**🎯 Instructor Note**</font> Expected: far above (903.1), because the weights start random. It falls quickly after that.

```python
import keras
keras.utils.set_random_seed(42)
model = keras.Sequential([keras.Input(shape=(1,)), keras.layers.Dense(1)])
model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01), loss="mse")
history = model.fit(x, y, epochs=30, batch_size=8, verbose=0)
losses = history.history["loss"]
print([round(l, 1) for l in losses[:6]])
print([round(l, 1) for l in losses[-6:]])
```

**Output**

```
[903.1, 86.4, 78.3, 73.5, 69.1, 65.1]
[31.7, 31.1, 30.5, 30.1, 29.6, 29.2]
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** Fixes the random starting weights, so the run repeats exactly.
- **Line 3** One input (distance) and one neuron: one weight and one bias.
- **Line 4** `SGD` is plain gradient descent, here with learning rate 0.01. `loss="mse"` is Topic 1's score.
- **Line 5** `fit` is the loop: for each batch of 8 rides, predict, calculate the loss, find the slope for every weight, and update. That is 15 updates per epoch and 30 epochs.
- **Lines 6–8** `history` stores the average loss of each epoch. It falls from 903.1 to 29.2.

<p align="center"><img src="images/03_keras_loss.png" alt="Line chart of training loss per epoch on a log scale for learning rate 0.01: it falls from 903.1 at epoch 1 to about 86 at epoch 2, then keeps sliding down to 29.2 at epoch 30" width="900"></p>

> <font color='green'>**Result**</font> Keras ran 450 gradient descent updates, the same rule as Topic 2, on both weights at once. The loss dropped at every epoch.

### <font color='green'>Extending it: What did the network learn?</font>

> <font color='purple'>**Which base fare and per-km rate did it end with, and how close is that to the best straight line?**</font>

```python
w_learned, b_learned = model.layers[0].get_weights()
print("learned per km:", w_learned.ravel().round(2), " base:", b_learned.round(2))
print("best line (polyfit):", np.polyfit(x, y, 1).round(2))
print(model.predict(np.array([[1.0], [3.0], [4.5]]), verbose=0).round(1).ravel())
```

**Output**

```
learned per km: [16.41]  base: [21.59]
best line (polyfit): [14.82 26.23]
[38.  70.8 95.5]
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** The neuron's weight and bias after training.
- **Line 3** `np.polyfit` calculates the best straight line directly: ₹26.23 + ₹14.82 per km. That is what linear regression gives.
- **Line 4** Quotes for 1 km, 3 km and 4.5 km rides.

> <font color='green'>**Result**</font> After 30 epochs the network is close but not finished: ₹21.59 + ₹16.41 per km, against the best ₹26.23 + ₹14.82. More epochs would keep closing the gap, and the loss still dropped in the last epoch (29.6 to 29.2).

### <font color='purple'>Quiz 3</font>

**Question:** `model.fit(x, y, epochs=30, batch_size=8)` runs on 120 rides. How many times are the weights updated?

**Options:**
- A) 30
- B) 120
- C) 240
- D) 450

**Correct Answer:** D

**Explanation:**
- **A)** Wrong: 30 is the number of epochs; each epoch holds several updates.
- **B)** Wrong: 120 is the number of rides; the weights change once per batch, not once per ride.
- **C)** Wrong: $30 \times 8$ multiplies the epochs by the batch size instead of by the number of batches.
- **D)** Correct: $120 / 8 = 15$ batches per epoch, and $15 \times 30 = 450$ updates.

---

## <font color='blue'>Topic 4: Choosing the Learning Rate</font> `30 min`

> <font color='purple'>**Learning rate 0.01 worked. What happens to the same model with 0.1, ten times bigger, or 0.001, ten times smaller?**</font>

### <font color='green'>Example: Train the same model twice</font>

> <font color='purple'>**With 0.1 and with 0.001, how do the loss and the per-km weight move, update by update?**</font>

To watch every update, we record the weight after each batch using a **callback**: a small object that Keras calls at set moments during training.

```python
class StepWeights(keras.callbacks.Callback):
    def on_train_begin(self, logs=None):
        self.w = []
    def on_train_batch_end(self, batch, logs=None):
        self.w.append(float(self.model.layers[0].get_weights()[0][0, 0]))
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 2–3** At the start of training, begin an empty list.
- **Lines 4–5** After every batch, save the current per-km weight.

```python
def train(lr):
    keras.utils.set_random_seed(42)
    m = keras.Sequential([keras.Input(shape=(1,)), keras.layers.Dense(1)])
    m.compile(optimizer=keras.optimizers.SGD(learning_rate=lr), loss="mse")
    steps = StepWeights()
    return m.fit(x, y, epochs=30, batch_size=8, verbose=0, callbacks=[steps]).history["loss"], steps.w, m
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 2–4** The same model and the same starting weights as Topic 3. Only the learning rate changes.
- **Line 6** Returns the loss per epoch, the weight after every update, and the trained model.

**Predict before running: What will happen?** Which rate reaches the lowest loss after 30 epochs?

> <font color="red">**🎯 Instructor Note**</font> Most learners say 0.1, since "bigger steps arrive sooner". It drops fastest at first, but then stalls above both 0.01 and the best line.

```python
loss_high, w_high, m_high = train(0.1)
loss_low, w_low, m_low = train(0.001)
print("loss every 6th epoch, lr 0.1  :", [round(l, 1) for l in loss_high[::6]])
print("loss every 6th epoch, lr 0.001:", [round(l, 1) for l in loss_low[::6]])
print("w, first 6 steps, lr 0.1  :", [round(v, 1) for v in w_high[:6]])
print("w, first 6 steps, lr 0.001:", [round(v, 1) for v in w_low[:6]])
print("w, last 6 steps,  lr 0.1  :", [round(v, 1) for v in w_high[-6:]])
print("w, last 6 steps,  lr 0.001:", [round(v, 1) for v in w_low[-6:]])
```

**Output**

```
loss every 6th epoch, lr 0.1  : [481.4, 36.8, 37.4, 37.5, 37.5]
loss every 6th epoch, lr 0.001: [3103.2, 233.3, 90.8, 80.8, 77.5]
w, first 6 steps, lr 0.1  : [32.4, 11.7, 27.4, 17.9, 21.7, 19.5]
w, first 6 steps, lr 0.001: [1.6, 1.9, 2.2, 2.5, 3.0, 3.2]
w, last 6 steps,  lr 0.1  : [14.6, 15.7, 14.8, 17.8, 12.7, 16.3]
w, last 6 steps,  lr 0.001: [20.5, 20.5, 20.5, 20.5, 20.5, 20.5]
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 3, rate 0.1** The loss drops fast, then gets stuck near 37.5, above the 29.2 that rate 0.01 reached.
- **Line 5, rate 0.1** The weight jumps 32.4 → 11.7 → 27.4 → 17.9: every update overshoots the bottom of the valley and lands on the other side.
- **Line 7, rate 0.1** Even after 450 updates it still hops between 12.7 and 17.8 around the best value of 14.82. It never settles.
- **Lines 4 and 6, rate 0.001** The weight creeps up by about 0.3 per update. The loss is still 77.5 at epoch 25, three times the best possible 24.8.

```python
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(loss_high, label="lr 0.1"); axes[0].plot(loss_low, label="lr 0.001")
axes[0].set_yscale("log"); axes[0].set_xlabel("Epoch"); axes[0].set_title("Training loss per epoch"); axes[0].legend()
axes[1].plot(w_high, label="lr 0.1"); axes[1].plot(w_low, label="lr 0.001")
axes[1].axhline(14.82, color="grey", ls="--"); axes[1].set_xlabel("Step"); axes[1].set_title("Weight (Rs per km) after each step"); axes[1].legend()
plt.show()
```

**Output**

<p align="center"><img src="images/04_learning_rates.png" alt="Two charts. Left: training loss per epoch on a log scale; learning rate 0.1 falls from 481 to a flat line near 37.5 within 4 epochs, while 0.001 slides slowly from 3103 to 75. Right: the per-km weight after each of 450 updates; 0.1 spikes between about 12 and 32 early and keeps hopping either side of the dashed best value 14.82 to the end, while 0.001 rises smoothly from 1.6 and levels off near 20.5" width="900"></p>

#### <font color='#c2410c'>Code Explanation</font>

- **Line 4** A log scale, so 3,103 and 37 fit on one chart.
- **Line 6** The dashed line is the best per-km weight from `polyfit` (14.82).

> <font color='green'>**Result**</font> Too high (0.1): each update jumps across the valley, so the weight hops around the best value and the loss stalls above it. Too low (0.001): each update is tiny, so after 450 updates the model is still far from good.

### <font color='green'>Extending it: Why the learning rate matters so much</font>

> <font color='purple'>**The model, the data and the 30 epochs were identical. Why did one number change the result this much?**</font>

#### <font color='#c2410c'>Logic Explanation</font>

| Learning rate | Each update | What you see | What to do |
|:-:|:--|:--|:--|
| Too high (0.1 here) | Overshoots the bottom of the valley | The weight jumps around; the loss stalls or even blows up | Lower it, about ten times |
| About right (0.01 here) | Lands closer to the bottom each time | The loss falls steadily | Keep it; add epochs if the loss is still falling |
| Too low (0.001 here) | Moves a tiny amount | The loss falls slowly and is far from done when training stops | Raise it, or train much longer |

"High" and "low" depend on the data. These rides run 0.5 to 4.5 km. With longer distances the valley is steeper, so the same 0.1 could make the loss explode instead of bounce. That is why the learning rate is usually the first setting to tune, and why scaling the inputs (as in the preprocessing session) makes a good rate easier to find.

> <font color='green'>**Result**</font> The learning rate decides whether training settles, bounces or crawls, so it is one of the most important choices when training a network.

### <font color='purple'>Quiz 4</font>

**Question:** A teammate trains a model and records the weight after each update: 32.4, 11.7, 27.4, 17.9, 21.7. What should they try next?

**Options:**
- A) Lower the learning rate, for example from 0.1 to 0.01
- B) Raise the learning rate to 1.0 so it settles faster
- C) Keep the rate and train for 300 epochs
- D) Set the learning rate to 0.000001 to be completely safe

**Correct Answer:** A

**Explanation:**
- **A)** Correct: the weight jumps across the valley on every update, which is the sign of a rate that is too high.
- **B)** Wrong: bigger updates overshoot even further and can make the loss blow up.
- **C)** Wrong: with 0.1, the weight was still hopping between 12.7 and 17.8 after 450 updates; more epochs keep it hopping.
- **D)** Wrong: updates that small barely move the weight, so training would take far too long (0.001 was already too slow).

---

## <font color='blue'>Closing: Outcome & Summary</font> `10 min`

Back to the pricing team's two failed retrains.

> <font color='purple'>**1. How do we know which model is better?**</font>

Compare their losses: one number that adds up every fare mistake, with big misses counting most (Topic 1).

> <font color='purple'>**2. How does the network find its weights?**</font>

Gradient descent: find the slope of the loss for each weight and move against it, a little each update (Topic 2). Keras repeats this for every weight, batch after batch (Topic 3).

> <font color='purple'>**3. Which learning rate should the nightly retrain use?**</font>

```python
for lr in [0.1, 0.01, 0.001]:
    losses_lr, ws, m = train(lr)
    w_, b_ = [float(v.ravel()[0]) for v in m.layers[0].get_weights()]
    print(f"lr {lr:<6} final loss {losses_lr[-1]:6.1f}  per km {w_:5.2f}  base {b_:5.2f}  3 km fare {b_ + 3 * w_:5.1f}  last 15 steps w {min(ws[-15:]):.1f}-{max(ws[-15:]):.1f}")
```

**Output**

```
lr 0.1    final loss   37.5  per km 16.33  base 25.86  3 km fare  74.9  last 15 steps w 12.7-17.8
lr 0.01   final loss   29.2  per km 16.41  base 21.59  3 km fare  70.8  last 15 steps w 16.3-16.7
lr 0.001  final loss   75.0  per km 20.52  base  9.40  3 km fare  71.0  last 15 steps w 20.5-20.5
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** The same model trained three times, changing only the learning rate (Topic 4).
- **Line 4** For each rate: final loss (Topic 1), learned weights (Topics 2 and 3), the 3 km quote, and how far the weight still moved in the last epoch.

<p align="center"><img src="images/05_outcome.png" alt="The 120 rides with three learned fare lines: learning rate 0.1 gives 25.86 plus 16.33 per km (loss 37.5); 0.01 gives 21.59 plus 16.41 per km (loss 29.2), running through the middle of the rides; 0.001 gives 9.40 plus 20.52 per km (loss 75.0), which sits far below the short rides" width="900"></p>

### <font color='green'>Outcome</font>

| After 30 epochs | lr 0.1 | lr 0.01 | lr 0.001 |
|:--|:-:|:-:|:-:|
| Final loss (MSE) | 37.5 | 29.2 | 75.0 |
| Per-km weight in the last epoch | jumps between 12.7 and 17.8 | steady, 16.3 to 16.7 | steady at 20.5, but wrong |
| Quote for a 0.5 km ride | ₹34.03 | ₹29.80 | ₹19.66 |

> <font color='green'>**Therefore,**</font> the network learns its fare rule by gradient descent on the MSE loss, and for these rides the nightly retrain should use a learning rate of 0.01. It reaches the lowest loss (29.2) with a steady weight, so quotes stop jumping between retrains. The trade-off: 30 epochs is not quite enough to reach the best line (loss 24.8), so the team should run more epochs and watch for the loss to flatten. Short trips still fall below the ₹35 minimum, which the app should apply as a separate rule.

> <font color="red">**🎯 Instructor Note**</font> Reveal the poll: B, 0.01. A bounces and C crawls; D is wrong because a rate that is too high never settles, however long it trains.

### <font color='green'>Summary</font>

| Learning objective | Takeaway |
|:--|:--|
| What a loss function measures | One number for all the mistakes; MSE squares each error, so big misses count most. Training pushes it down. |
| Gradient descent | Find the slope of the loss for each weight and move against it: $w \leftarrow w - \eta \times \text{slope}$. |
| Keras training loop | `compile` picks the loss and the optimizer; `fit` runs the batches and epochs; `history` shows the loss falling. |
| Learning rate 0.1 vs 0.001 | Too high jumps around the valley; too low barely moves. It is the first setting to tune. |
| **Practical value** | When a model trains badly, you can now read its loss curve and say whether to lower the rate, raise it, or train longer. |

---

# <font color='red'>Launch the Feedback Poll</font>

> <font color="red">**🎯 Instructor Note**</font> Reminder: launch the feedback poll now to collect learner feedback.
