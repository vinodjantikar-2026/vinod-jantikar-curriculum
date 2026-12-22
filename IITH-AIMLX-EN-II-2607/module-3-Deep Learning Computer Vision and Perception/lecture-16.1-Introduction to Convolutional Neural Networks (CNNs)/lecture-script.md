# <font color='#1d4ed8'>Lecture Script: Introduction to Convolutional Neural Networks (CNNs)</font>

---

## <font color='blue'>Agenda</font>

The lecture runs as four topics. Each topic ends with a quiz.

| Topic | What we do | Learning objectives covered | Minutes |
|:-:|:--|:--|:-:|
| 1 | Slide a small filter over a photo | Understand what makes CNNs special for image tasks - small filters scan the image to detect features rather than treating every pixel independently | 30 |
| 2 | Stack the layers of a CNN | build a simple CNN model using Keras in Google Colab | 20 |
| 3 | Train it and test it on unseen vehicles | train it on a small image classification task and evaluate its accuracy on test images | 30 |
| 4 | Look inside the trained CNN | Visualise the feature maps (outputs of the first convolutional layer) of your trained CNN on a sample image using Matplotlib in Google Colab; look at what each filter has learned to detect and describe what you see - some filters will highlight edges, others will respond to colour contrast; understand that deeper layers build on these simple features to detect more complex shapes | 30 |
| — | Closing: Outcome & Summary | | 10 |
| | **Total** | | **120** |

> <font color="red">**🎯 Instructor Note**</font> Pace: spend the time on Topic 1 (one filter by hand) and Topic 4 (reading the maps). Topic 2 is mostly familiar Keras code, so keep it moving.

---

## <font color='blue'>Scenario</font>

9:40 pm, lane 4 of a highway toll plaza. A large blue truck rolls up, and the FASTag reader beeps.

- **Reader:** "Tag says: car. Car toll charged. Gate open."
- **Lane operator:** "That was a truck!"
- **Supervisor:** "The tag was issued for a car, then stuck on a truck. Our system only reads the tag. Nobody looks at the vehicle."

Every lane already has a camera that takes a side photo of each vehicle. A Paytm-style FASTag company wants that photo checked against the tag: if the tag says **car** and the camera sees a **truck**, send the vehicle to a manual check. It has 150 labelled photos: 50 buses, 50 cars and 50 trucks, each 32 × 32 pixels.

> <font color="red">**🎯 Instructor Note**</font> The company is only the setting; `toll_vehicles.npz` (150 drawn pictures, 6 of them dark on purpose) is invented for teaching, so upload it to Colab first.
> Outputs came from TensorFlow 2.17 with Keras 3.16 on CPU; a newer Colab version shows the same pattern, but decimals can differ.

---

## <font color='blue'>Problem Statement</font>

The team's first try was a dense network like the ones from last week. It read almost all its training photos correctly, then went live and called 9 of 15 trucks a bus or a car. Honest truck drivers waited in the manual lane, and truck owners with car tags drove through. The network had 98,435 weights, so size was not the problem.

> <font color='purple'>**How can a network recognise a truck wherever it stands in the photo, with few weights and few photos, and how do we check what it is looking at?**</font>

> <font color="red">**🎯 Instructor Note**</font> Poll: "What would help most? A) more neurons in the dense layers, B) small filters that slide over the photo, C) more epochs, D) bigger photos." Give learners 30 seconds to respond in chat. Reveal the answer in the Closing.

---

## <font color='blue'>What We Will Use</font>

NumPy and Matplotlib from the image session, and two new Keras layers.

| Topic | Tools | In one line |
|:-:|:--|:--|
| 1 | a 3 × 3 NumPy array, a `scan` function | Slide one small filter over a photo by hand |
| 2 | `layers.Conv2D`, `layers.MaxPooling2D`, `Flatten`, `Dense` | Let Keras learn many filters, shrink their outputs, then decide |
| 3 | `train_test_split`, `fit`, `evaluate`, `pd.crosstab` | Train on 105 photos, judge on 45 unseen ones |
| 4 | `keras.Model(model.inputs, layer.output)`, `imshow` | Take the output of an inner layer and draw it |

---

## <font color='blue'>How: Walking Through the Toll Photos</font>

```mermaid
flowchart LR
    A["Topic 1<br>One filter slides"] --> B["Topic 2<br>Build the CNN"]
    B --> C["Topic 3<br>Train and test"]
    C --> D["Topic 4<br>See what it learned"]
    D --> E["Closing<br>Catch wrong tags"]
    style A fill:#2563eb,stroke:#1e3a8a,color:#ffffff
    style B fill:#16a34a,stroke:#14532d,color:#ffffff
    style C fill:#b45309,stroke:#78350f,color:#ffffff
    style D fill:#7c3aed,stroke:#4c1d95,color:#ffffff
    style E fill:#dc2626,stroke:#7f1d1d,color:#ffffff
```

---

## <font color='blue'>Topic 1: Small Filters That Scan the Photo</font> `30 min`

> <font color='purple'>**The dense network looked at every pixel and still missed trucks. What should it look at instead?**</font>

In the image session you found cracks by subtracting neighbouring pixels: a big jump meant an edge. You wrote that rule yourself. Today the same idea becomes a layer of a neural network, and the network finds its own rules.

### <font color='green'>Example: One filter on one small piece of a photo</font>

> <font color='purple'>**How does a 3 × 3 grid of numbers find the front of a bus?**</font>

```python
import numpy as np
import matplotlib.pyplot as plt
data = np.load("toll_vehicles.npz")
images, labels, ids = data["images"], data["labels"], data["ids"]
print(images.shape, images.dtype, images.min(), images.max())
fig, axes = plt.subplots(2, 5, figsize=(11, 4.8))
for ax, i in zip(axes.ravel(), range(10)):
    ax.imshow(images[i]); ax.set_title(f"{ids[i]}: {labels[i]}"); ax.axis("off")
plt.tight_layout(); plt.show()
```

**Output**

```
(150, 32, 32, 3) uint8 0 247
```

<p align="center"><img src="images/01_ten_vehicles.png" alt="Ten drawn side views of vehicles in two rows, titled with id and label: buses with a row of five windows, cars with a low body and a cabin, trucks with a box and a separate cab. Colours differ, and vehicles stand at different places in their photos" width="900"></p>

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 3–4** The same `.npz` layout as the sleeper patches: photos, labels and ids.
- **Line 5** 150 photos × 32 rows × 32 columns × 3 colour channels, values 0 to 247.
- **Output** Colour does not decide the class: there are blue buses, blue cars and blue trucks. Position does not either: vehicles stand further left, right, up or down from photo to photo.

A **filter** is a small grid of weights. Place it on a patch of the photo, multiply each weight by the pixel under it, and add up the results.

$$\boxed{\text{response} = \sum_{i=1}^{3}\sum_{j=1}^{3} \text{weight}_{ij} \times \text{pixel}_{ij}}$$

The filter below subtracts the left column from the right one, so it answers: "Does the photo get brighter from left to right here?"

**Predict before running: What will happen?** The bus ends at column 22 and the sky starts at column 23. Which of the four positions gives the largest response?

> <font color="red">**🎯 Instructor Note**</font> Expected: columns 21–23, where the left column is bus and the right column is sky. Columns 23–25 are all sky, so about 0.

```python
X = images.astype("float32") / 255.0
gray = X[0].mean(axis=2)
vertical = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
front = gray[12:15, 20:26]
print(front.round(2))
for c in range(4):
    print(f"columns {20 + c}-{22 + c}:", (front[:, c:c + 3] * vertical).sum().round(2))
```

**Output**

```
[[0.28 0.3  0.38 0.69 0.67 0.68]
 [0.29 0.31 0.38 0.68 0.65 0.64]
 [0.27 0.29 0.36 0.67 0.68 0.68]]
columns 20-22: 0.28
columns 21-23: 1.15
columns 22-24: 0.87
columns 23-25: -0.04
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** Divide by 255 first, as in the image session.
- **Line 2** One brightness per pixel for photo T2001, a blue bus.
- **Line 3** The filter: −1 on the left, 0 in the middle, +1 on the right.
- **Line 4** Rows 12 to 14, columns 20 to 25: the front end of the bus and the sky beyond it.
- **Lines 6–7** Slide the filter one column at a time.

By hand for columns 21–23, with the rounded pixels: $(0.69 - 0.30) + (0.68 - 0.31) + (0.67 - 0.29) = 0.39 + 0.37 + 0.38 = 1.14$. The code says 1.15 because it uses unrounded pixels.

> <font color='green'>**Result**</font> Where the bus ends the filter answers 1.15; on plain sky it answers −0.04. One small grid of weights has become an edge detector.

### <font color='green'>Extending it: Scan the whole photo</font>

> <font color='purple'>**What do we get if the filter visits every position?**</font>

```python
def scan(photo, filt):
    k = filt.shape[0]
    n = photo.shape[0] - k + 1
    out = np.zeros((n, n))
    for r in range(n):
        for c in range(n):
            out[r, c] = (photo[r:r + k, c:c + k] * filt).sum()
    return out
v_map, h_map = scan(gray, vertical), scan(gray, vertical.T)
print(v_map.shape, v_map.max().round(2), h_map.min().round(2))
```

**Output**

```
(30, 30) 1.18 -0.94
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 2–3** A 3 × 3 filter fits $32 - 3 + 1 = 30$ positions across and 30 down.
- **Lines 5–7** Visit every position and store the response.
- **Line 9** `vertical.T` turns the filter on its side, so it compares the row below with the row above: a horizontal-edge filter.
- **Output** A 30 × 30 grid of responses, called a **feature map**. Positive means "brighter to the right" (or below), negative means "darker".

```python
fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
axes[0].imshow(X[0]); axes[0].set_title(f"{ids[0]}: {labels[0]}")
axes[1].imshow(np.abs(v_map), cmap="gray"); axes[1].set_title("Vertical-edge filter")
axes[2].imshow(np.abs(h_map), cmap="gray"); axes[2].set_title("Horizontal-edge filter")
for ax in axes: ax.axis("off")
plt.tight_layout(); plt.show()
```

**Output**

<p align="center"><img src="images/02_two_filters.png" alt="Left: T2001, a blue bus with five windows. Middle: the vertical-edge map lights up at the front and back ends of the bus, the sides of the wheels and faintly at the window sides. Right: the horizontal-edge map lights up along the roof, the window line, the bottom of the bus and the road line" width="900"></p>

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 3–4** `np.abs` shows strong responses of either sign as bright spots.
- **Line 5** Hide the axis ticks on all three pictures.

> <font color='green'>**Result**</font> Two filters of nine numbers each give two different views of the same bus: one shows its ends and wheel sides, the other its roof, window line and road. A CNN layer is a set of such filters working side by side.

### <font color='green'>Extending it: Move the bus 4 columns to the right</font>

> <font color='purple'>**The next bus stops a little further along. What changes for a dense network, and what changes for a filter?**</font>

> <font color="red">**🎯 Instructor Note**</font> Ask for a guess first: "Will the strongest response change its value, its place, or both?" Expected: only its place, by 4 columns.

```python
moved = np.roll(gray, 4, axis=1)
m_map = scan(moved, vertical)
print("pixels that changed by more than 0.1:", (np.abs(moved - gray) > 0.1).sum(), "of", gray.size)
for name, m in [("original", v_map), ("moved", m_map)]:
    r, c = np.unravel_index(m.argmax(), m.shape)
    print(f"{name:8} strongest response {m.max():.2f} at row {r}, column {c}")
print("weights for one dense neuron:", 32 * 32 * 3 + 1, "| for one 3x3 colour filter:", 3 * 3 * 3 + 1)
```

**Output**

```
pixels that changed by more than 0.1: 158 of 1024
original strongest response 1.18 at row 23, column 19
moved    strongest response 1.18 at row 23, column 23
weights for one dense neuron: 3073 | for one 3x3 colour filter: 28
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** `np.roll` shifts every column 4 places right; the last 4 columns wrap round to the left side.
- **Line 5** `argmax` gives the place of the largest value as one number; `unravel_index` turns it into a row and a column.
- **Line 7** A dense neuron needs one weight per input value plus a bias: $32 \times 32 \times 3 + 1 = 3{,}073$. A colour filter covers 3 × 3 pixels in 3 channels plus a bias: $27 + 1 = 28$.
- **Output** 158 of 1,024 pixels changed. A dense neuron has a separate weight for each input, so it must learn the bus again at the new place. The filter gives the same 1.18, 4 columns further right.

> <font color='green'>**Result**</font> A filter uses the same few weights everywhere, so it finds a pattern wherever it stands. That is what makes CNNs special: fewer weights, and no need to relearn each position.

> <font color='#b45309'>**Common mistake**</font> Saying "the CNN does not care about position at all". The response moves with the bus; only its strength stays the same. The layers after it still have to cope with a moved map.

### <font color='purple'>Quiz 1</font>

**Question:** The filter `[[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]` sits on a patch where every pixel is 0.8. What is the response, and what does it mean?

**Options:**
- A) 2.4: the patch is bright
- B) 0: there is no left-to-right change here
- C) 7.2: all nine pixels are added up
- D) 0.8: the filter returns the average pixel

**Correct Answer:** B

**Explanation:**
- **A)** Wrong: $3 \times 0.8 = 2.4$ is only the right column; the left column takes away the same 2.4.
- **B)** Correct: $2.4 - 2.4 = 0$. This filter reacts to change, not to brightness.
- **C)** Wrong: $9 \times 0.8 = 7.2$ ignores the weights −1 and 0.
- **D)** Wrong: an averaging filter would need nine weights of $1/9$.

---

## <font color='blue'>Topic 2: Building the CNN in Keras</font> `20 min`

> <font color='purple'>**We chose −1, 0 and 1 by hand. How do we give a network many filters and let it choose the numbers itself?**</font>

### <font color='green'>Example: Stack the layers</font>

> <font color='purple'>**Which layers turn a photo into three scores: bus, car, truck?**</font>

**Predict before running: What will happen?** A 3 × 3 filter scans a 32 × 32 photo. What size is each map in the first row of the output?

> <font color="red">**🎯 Instructor Note**</font> Expected: 30 × 30, as in the `scan` function. Common wrong guess: 32 × 32.

```python
import keras
from keras import layers
keras.utils.set_random_seed(42)
model = keras.Sequential([
    keras.Input(shape=(32, 32, 3)),
    layers.Conv2D(8, 3, activation="relu"), layers.MaxPooling2D(2),
    layers.Conv2D(16, 3, activation="relu"), layers.MaxPooling2D(2),
    layers.Flatten(), layers.Dense(3, activation="softmax")])
for layer in model.layers:
    print(f"{layer.__class__.__name__:13} {str(layer.output.shape):20} {layer.count_params():>6,}")
```

**Output**

```
Conv2D        (None, 30, 30, 8)       224
MaxPooling2D  (None, 15, 15, 8)         0
Conv2D        (None, 13, 13, 16)    1,168
MaxPooling2D  (None, 6, 6, 16)          0
Flatten       (None, 576)               0
Dense         (None, 3)             1,731
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 6, `Conv2D(8, 3)`** 8 filters of 3 × 3. Each makes one feature map, and ReLU turns negative responses into 0.
- **Line 6, `MaxPooling2D(2)`** Shrinks each map by keeping the largest value in every 2 × 2 square.
- **Line 7** 16 more filters. They scan the 8 small maps, not the photo.
- **Line 8** `Flatten` lays the maps out in one row; `Dense(3)` with softmax gives three scores that add up to 1.
- **Lines 9–10** Each layer's output shape and weight count. `None` stands for the number of photos.

Check the shapes and weights by hand:

| Layer | Output size | Weights |
|:--|:--|:--|
| Conv2D, 8 filters | $32 - 3 + 1 = 30$ | $(3 \times 3 \times 3 + 1) \times 8 = 224$ |
| MaxPooling2D | $30 / 2 = 15$ | 0: it only picks the largest |
| Conv2D, 16 filters | $15 - 3 + 1 = 13$ | $(3 \times 3 \times 8 + 1) \times 16 = 1{,}168$ |
| MaxPooling2D | $13 / 2 = 6.5$, rounded down to 6 | 0 |
| Flatten | $6 \times 6 \times 16 = 576$ | 0 |
| Dense, 3 classes | 3 | $(576 + 1) \times 3 = 1{,}731$ |

$$224 + 1{,}168 + 1{,}731 = 3{,}123 \text{ weights}$$

> <font color='green'>**Result**</font> The whole CNN has 3,123 weights, about the size of **one** dense neuron (3,073) that looks at the full photo.

### <font color='green'>Extending it: Max pooling on sixteen numbers</font>

> <font color='purple'>**What survives when a 4 × 4 map shrinks to 2 × 2?**</font>

```python
corner = np.array([[0.1, 0.0, 0.2, 0.9],
                   [0.0, 0.3, 0.1, 0.8],
                   [0.0, 0.0, 0.4, 0.4],
                   [0.7, 0.1, 0.5, 0.2]])
print(corner.reshape(2, 2, 2, 2).max(axis=(1, 3)))
```

**Output**

```
[[0.3 0.9]
 [0.7 0.5]]
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 1–4** A small feature map. Ask learners to circle the largest number in each 2 × 2 square first.
- **Line 5** `reshape` groups the map into four 2 × 2 squares, and `max` keeps the largest of each: 0.3, 0.9, 0.7, 0.5.

> <font color='green'>**Result**</font> Pooling keeps "how strongly was the pattern seen around here?" and drops the exact pixel. A small shift of the vehicle often leaves the pooled value unchanged, and the next layer has four times fewer values to read.

> <font color='#b45309'>**Common mistake**</font> Giving `Input` the shape `(32, 32)`. `Conv2D` needs height, width **and** channels, so a grey photo must be `(32, 32, 1)`.

### <font color='purple'>Quiz 2</font>

**Question:** Grey photos of 28 × 28 pixels, input shape `(28, 28, 1)`, go into `Conv2D(4, 3)`. What is the output size, and how many weights does the layer have?

**Options:**
- A) 28 × 28 × 4, with 36 weights
- B) 26 × 26 × 1, with 10 weights
- C) 26 × 26 × 4, with 112 weights
- D) 26 × 26 × 4, with 40 weights

**Correct Answer:** D

**Explanation:**
- **A)** Wrong: the filter fits only $28 - 3 + 1 = 26$ positions, and 36 forgets the 4 biases.
- **B)** Wrong: this is one filter; the layer has 4, and each makes its own map.
- **C)** Wrong: $28 \times 4 = 112$ is the count for a 3-channel colour photo.
- **D)** Correct: $28 - 3 + 1 = 26$, one map per filter, and $(3 \times 3 \times 1 + 1) \times 4 = 40$.

---

## <font color='blue'>Topic 3: Training and Testing on Vehicles</font> `30 min`

> <font color='purple'>**The filters start as random numbers. Can 105 photos teach them to tell a truck from a car?**</font>

### <font color='green'>Example: Train on 105 photos, test on 45</font>

> <font color='purple'>**How often is the CNN right on photos it has never seen?**</font>

```python
from sklearn.model_selection import train_test_split
names = ["bus", "car", "truck"]
y = np.array([names.index(l) for l in labels])
X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
    X, y, ids, test_size=45, stratify=y, random_state=42)
print(X_train.shape, X_test.shape, np.bincount(y_train), np.bincount(y_test))
```

**Output**

```
(105, 32, 32, 3) (45, 32, 32, 3) [35 35 35] [15 15 15]
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 3** Names become numbers: bus 0, car 1, truck 2.
- **Lines 4–5** `stratify=y` keeps the classes balanced: 35 of each for training, 15 of each for testing.

**Predict before running: What will happen?** With three balanced classes, where will accuracy start at epoch 1?

> <font color="red">**🎯 Instructor Note**</font> Expected: near one in three (0.343), because the filters are still almost random. The final test accuracy is 0.933.

```python
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
history = model.fit(X_train, y_train, epochs=40, batch_size=16, verbose=0)
for e in [1, 5, 10, 20, 30, 40]:
    print(f"epoch {e:>2}: loss {history.history['loss'][e-1]:.3f}  accuracy {history.history['accuracy'][e-1]:.3f}")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print("test accuracy:", round(test_acc, 3))
```

**Output**

```
epoch  1: loss 1.105  accuracy 0.343
epoch  5: loss 1.049  accuracy 0.638
epoch 10: loss 0.941  accuracy 0.762
epoch 20: loss 0.570  accuracy 0.886
epoch 30: loss 0.293  accuracy 0.971
epoch 40: loss 0.167  accuracy 0.981
test accuracy: 0.933
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** `sparse_categorical_crossentropy` is the loss for choosing one of several classes when the labels are whole numbers.
- **Line 2** Gradient descent as before. This time it also adjusts the numbers inside the filters.
- **Lines 5–6** Test accuracy 0.933: $42 / 45$ unseen vehicles named correctly.

> <font color='green'>**Result**</font> Nobody told the network to look for edges. It set its own filter weights and reached 93.3% on unseen photos.

### <font color='green'>Extending it: Look at the three mistakes</font>

> <font color='purple'>**Which vehicles does it get wrong, and how sure was it?**</font>

```python
import pandas as pd
probs = model.predict(X_test, verbose=0)
pred = probs.argmax(axis=1)
to_name = np.array(names)
print(pd.crosstab(to_name[y_test], to_name[pred], rownames=["true"], colnames=["model says"]))
wrong = np.where(pred != y_test)[0]
for i in wrong:
    print(f"{id_test[i]} true {names[y_test[i]]:5} | bus {probs[i][0]:.2f}  car {probs[i][1]:.2f}  truck {probs[i][2]:.2f}")
```

**Output**

```
model says  bus  car  truck
true
bus          15    0      0
car           1   14      0
truck         1    1     13
T2026 true truck | bus 0.00  car 0.99  truck 0.01
T2141 true car   | bus 0.58  car 0.24  truck 0.18
T2019 true truck | bus 0.71  car 0.04  truck 0.25
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 3** The class with the highest score wins.
- **Line 5** The confusion matrix you read in the classification metrics session: rows are the truth, columns are the model's answer.
- **Lines 7–8** The three softmax scores for each mistake.

```python
fig, axes = plt.subplots(1, len(wrong), figsize=(9, 3.4))
for ax, i in zip(axes, wrong):
    ax.imshow(X_test[i]); ax.axis("off")
    ax.set_title(f"{id_test[i]}: {names[y_test[i]]}, model says {names[pred[i]]}", fontsize=10)
plt.tight_layout(); plt.show()
```

**Output**

<p align="center"><img src="images/03_wrong_three.png" alt="The three wrong test photos. T2026: a truck with a white box and blue cab, called a car. T2141: a dark car in a very dark photo, called a bus. T2019: a truck with a dark grey box and blue cab, called a bus" width="900"></p>

#### <font color='#c2410c'>Logic Explanation</font>

- **T2141** is one of the 6 dark photos, where the windows almost vanish. The scores are spread out (0.58, 0.24, 0.18), so the model was unsure.
- **T2026** is a clear photo, yet the model gives "car" 0.99. A high score is not proof of a correct answer.

> <font color='green'>**Result**</font> All 15 buses, 14 of 15 cars and 13 of 15 trucks are right. Low scores can be sent to a person, but confident mistakes will still slip through.

### <font color='green'>Extending it: The dense network on the same photos</font>

> <font color='purple'>**Is it the filters that help, or would any network do this well?**</font>

```python
keras.utils.set_random_seed(42)
dense = keras.Sequential([keras.Input(shape=(32, 32, 3)), layers.Flatten(),
                          layers.Dense(32, activation="relu"), layers.Dense(3, activation="softmax")])
dense.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h_dense = dense.fit(X_train, y_train, epochs=40, batch_size=16, verbose=0)
for name, m in [("dense", dense), ("CNN", model)]:
    tr, te = [m.evaluate(a, b, verbose=0)[1] for a, b in [(X_train, y_train), (X_test, y_test)]]
    print(f"{name:5} weights {m.count_params():>6,}  train {tr:.3f}  test {te:.3f}")
trucks = dense.predict(X_test[y_test == 2], verbose=0).argmax(axis=1)
print("dense network on 15 trucks:", {n: int((trucks == k).sum()) for k, n in enumerate(names)})
```

**Output**

```
dense weights 98,435  train 0.933  test 0.733
CNN   weights  3,123  train 0.981  test 0.933
dense network on 15 trucks: {'bus': 5, 'car': 4, 'truck': 6}
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 2–3** `Flatten` first: 3,072 separate inputs and no idea which pixels are neighbours.
- **Lines 4–5** Same loss, same optimizer, same 40 epochs.
- **Lines 6–8** Accuracy on the training and the test photos for both networks.
- **Lines 9–10** What the dense network calls the 15 test trucks: this is the failure from the Problem Statement.

```python
plt.figure(figsize=(10, 4))
plt.plot(range(1, 41), history.history["accuracy"], label="CNN (3,123 weights)")
plt.plot(range(1, 41), h_dense.history["accuracy"], label="Dense network (98,435 weights)")
plt.xlabel("Epoch"); plt.ylabel("Training accuracy"); plt.title("Same photos, same 40 epochs")
plt.legend(); plt.grid(alpha=0.3); plt.show()
```

**Output**

<p align="center"><img src="images/04_cnn_vs_dense.png" alt="Training accuracy over 40 epochs. The CNN line rises from 0.34 to 0.98. The dense network line starts near 0.30, rises more slowly and ends at about 0.91" width="900"></p>

> <font color='green'>**Result**</font> The dense network drops from 0.933 on training photos to 0.733 on new ones: the overfitting gap you met last week. The CNN, with about 31 times fewer weights, holds 0.933 on new photos.

> <font color="red">**🎯 Instructor Note**</font> With seed 1 the dense network got stuck at 0.333, while the CNN reached 0.911 with seeds 1 and 7. With only 45 test photos, one vehicle is worth 2.2 points, so do not read much into small gaps.

### <font color='purple'>Quiz 3</font>

**Question:** A dense network scores 0.933 on its training photos and 0.733 on test photos. A CNN scores 0.981 and 0.933. Which conclusion do the numbers support?

**Options:**
- A) The CNN copes better with new photos: its score drops by about 0.05, against 0.20 for the dense network
- B) The CNN is better because it has more weights
- C) The dense network is fine, since 0.933 equals the CNN's test score
- D) Both networks memorised the photos equally

**Correct Answer:** A

**Explanation:**
- **A)** Correct: $0.981 - 0.933 = 0.048$ against $0.933 - 0.733 = 0.200$.
- **B)** Wrong: it has fewer, 3,123 against 98,435.
- **C)** Wrong: this compares a training score with a test score; on new photos it is 0.733 against 0.933.
- **D)** Wrong: the dense network's gap is about four times larger.

---

## <font color='blue'>Topic 4: Looking Inside the Trained CNN</font> `30 min`

> <font color='purple'>**It names 42 of 45 vehicles correctly. Is it looking at the vehicle, and what did its filters turn into?**</font>

### <font color='green'>Example: Draw the 8 feature maps of one truck</font>

> <font color='purple'>**What does each first-layer filter see in truck T2009?**</font>

**Predict before running: What will happen?** How many maps will we get, and of what size?

> <font color="red">**🎯 Instructor Note**</font> Expected: 8 maps of 30 × 30, one per filter. Then let learners describe each map in chat before you explain.

```python
first = keras.Model(model.inputs, model.layers[0].output)
k = list(ids).index("T2009")
maps = first.predict(X[k:k + 1], verbose=0)[0]
print(maps.shape)
fig, axes = plt.subplots(3, 3, figsize=(8.5, 9))
axes[0, 0].imshow(X[k]); axes[0, 0].set_title(f"{ids[k]}: {labels[k]}")
for f, ax in enumerate(axes.ravel()[1:]):
    ax.imshow(maps[:, :, f], cmap="gray", vmin=0, vmax=maps.max()); ax.set_title(f"Filter {f}")
for ax in axes.ravel(): ax.axis("off")
plt.tight_layout(); plt.show()
```

**Output**

```
(30, 30, 8)
```

<p align="center"><img src="images/05_feature_maps.png" alt="A 3 by 3 grid. First the photo of T2009, a truck with a blue box and white cab. Filters 0 and 3 are fully black. Filter 1 shows a dim truck with thin outlines. Filter 2 shows faint right-hand edges. Filters 4 and 6 show a grey copy of the photo with the white cab brightest. Filters 5 and 7 are black except for thin horizontal lines under the truck and at the top of the cab window" width="900"></p>

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** A second model that shares the trained weights but stops after the first `Conv2D` layer.
- **Line 3** `X[k:k + 1]` keeps the photo inside a batch of one, the shape Keras expects.
- **Line 8** The same scale (0 to the largest value) for all maps, so brightness can be compared.

| What you see | Filters | In words |
|:--|:--|:--|
| A grey copy, white cab brightest | 4, 6 | Respond to brightness |
| Thin bright horizontal lines, the rest black | 5, 7 | Respond to horizontal edges |
| Weak outlines | 1, 2 | Respond to edges, faintly |
| Black | 0, 3 | Found nothing in **this** photo |

> <font color='green'>**Result**</font> The network taught itself edge filters much like our hand-made ones. Your own run may order the filters differently, because the starting weights are random.

### <font color='green'>Extending it: Test the filters on plain paint</font>

> <font color='purple'>**Filter 0 is black for a blue and white truck. Is it useless, or waiting for another colour?**</font>

```python
paints = {"grey sky": (175, 179, 183), "red paint": (190, 45, 40), "blue paint": (40, 80, 170), "white paint": (230, 230, 225)}
table = {}
for name, rgb in paints.items():
    flat = np.ones((1, 32, 32, 3), dtype="float32") * np.array(rgb) / 255
    table[name] = first.predict(flat, verbose=0)[0, 10, 10].round(2) + 0.0
every = first.predict(X, verbose=0)
table["strongest anywhere"] = every.max(axis=(0, 1, 2)).round(2) + 0.0
print(pd.DataFrame(table).rename_axis("filter").to_string())
```

**Output**

```
        grey sky  red paint  blue paint  white paint  strongest anywhere
filter
0           0.00       0.66        0.00         0.00                0.74
1           0.15       0.02        0.14         0.19                0.71
2           0.00       0.05        0.09         0.00                0.49
3           0.00       0.00        0.00         0.00                0.00
4           1.02       0.49        0.43         1.31                1.93
5           0.00       0.05        0.00         0.00                0.67
6           0.64       0.61        0.33         0.82                1.91
7           0.00       0.06        0.00         0.00                1.10
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 1–5** A photo of one flat colour has no edges, so any response comes from the colour alone.
- **Lines 6–7** The strongest response of each filter anywhere in the 150 photos.
- **Filter 0** answers 0.66 to red and 0 to the other three: a red detector.
- **Filter 7** is almost silent on every flat colour but reaches 1.10 somewhere in the photos: it needs an edge.
- **Filters 4 and 6** answer every colour, and white most of all: brightness.
- **Filter 3** never responds: a "dead" filter that ReLU holds at 0.

> <font color='green'>**Result**</font> Some filters became edge detectors, one became a red detector, two follow brightness and one learned nothing useful. These are the edges and colours from the image session, found by training instead of by us.

> <font color='#b45309'>**Common mistake**</font> Judging a filter from one photo. Filter 0 looked dead on T2009, yet it responds strongly to red paint. Check several photos first.

### <font color='green'>Extending it: What makes the second layer respond?</font>

> <font color='purple'>**The second layer scans feature maps, not pixels. What patterns does it find?**</font>

One value in the second layer comes from a 3 × 3 patch of the pooled maps. Each pooled value covers 2 × 2 responses, and each response covers 3 × 3 pixels. Together that is an 8 × 8 piece of the photo, against 3 × 3 for the first layer. We cut out the pieces that excite three of its filters most.

```python
second = keras.Model(model.inputs, model.layers[2].output)
deep = second.predict(X, verbose=0); print(deep.shape)
fig, axes = plt.subplots(3, 5, figsize=(9, 5.8))
for row, f in zip(axes, [7, 12, 8]):
    best = np.argsort(deep[:, :, :, f].max(axis=(1, 2)))[::-1][:5]
    for ax, i in zip(row, best):
        r, c = np.unravel_index(deep[i, :, :, f].argmax(), (13, 13))
        ax.imshow(X[i][2*r:2*r + 8, 2*c:2*c + 8]); ax.axis("off"); ax.set_title(f"Filter {f}: {labels[i]}", fontsize=10)
plt.tight_layout(); plt.show()
```

**Output**

```
(150, 13, 13, 16)
```

<p align="center"><img src="images/06_deeper_patches.png" alt="Three rows of five small photo pieces, 8 by 8 pixels each. Row one, filter 7: a dark wheel under a light body. Row two, filter 12: two dark windows side by side in a white body. Row three, filter 8: red body panels, most with part of a window, a wheel or a body edge" width="900"></p>

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** This time the model stops after the second `Conv2D`, which is layer number 2 when counting from 0.
- **Line 5** The 5 photos where filter `f` responds most.
- **Lines 7–8** The strongest spot at row `r`, column `c` covers photo rows `2r` to `2r + 7` and columns `2c` to `2c + 7`.

> <font color='green'>**Result**</font> The first layer finds edges and colours. The second combines them into parts: a wheel under a body, a pair of windows, a red panel. The dense layer then weighs the parts: bus, car or truck. Larger CNNs repeat this with more layers and reach more complex shapes.

### <font color='purple'>Quiz 4</font>

**Question:** A first-layer feature map is black everywhere for a blue bus, but bright over the whole body of a red car. What has this filter most likely learned?

**Options:**
- A) To detect cars
- B) To detect horizontal edges
- C) To respond to the colour red
- D) Nothing; the filter is dead

**Correct Answer:** C

**Explanation:**
- **A)** Wrong: a first-layer filter sees only 3 × 3 pixels, far too few to recognise a car.
- **B)** Wrong: an edge filter would light up thin lines, on the blue bus too, not the whole body.
- **C)** Correct: it responds across a flat red area and stays silent on blue, like our filter 0.
- **D)** Wrong: a dead filter gives 0 for every photo, and this one responds to the red car.

---

## <font color='blue'>Closing: Outcome & Summary</font> `10 min`

Back to lane 4, where a truck paid the car toll.

> <font color='purple'>**1. Why did the dense network miss trucks?**</font>

It had separate weights for every pixel, so a truck standing in a new spot looked new. A filter uses the same 28 weights everywhere (Topic 1), and the whole CNN needs only 3,123 weights (Topic 2).

> <font color='purple'>**2. Can the CNN catch a wrong tag?**</font>

Suppose three of the 45 test vehicles are trucks carrying car tags. We flag every vehicle whose tag and photo disagree.

```python
tags = to_name[y_test].copy()
tags[np.isin(id_test, ["T2090", "T2077", "T2121"])] = "car"
check = pd.DataFrame({"id": id_test, "tag": tags, "camera": to_name[pred], "truth": to_name[y_test]})
flagged = check[check["tag"] != check["camera"]]
print(flagged.to_string(index=False))
print("wrong tags caught:", (flagged["tag"] != flagged["truth"]).sum(), "of 3 | honest drivers stopped:", (flagged["tag"] == flagged["truth"]).sum(), "of 42")
```

**Output**

```
   id   tag camera truth
T2026 truck    car truck
T2090   car  truck truck
T2077   car  truck truck
T2121   car  truck truck
T2141   car    bus   car
T2019 truck    bus truck
wrong tags caught: 3 of 3 | honest drivers stopped: 3 of 42
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 1–2** Tags match the truth, except for three trucks that we give car tags.
- **Line 4** Flag a vehicle when the tag and the CNN (Topic 3) disagree.
- **Line 6** All 3 wrong tags are caught. The 3 honest drivers stopped are exactly the CNN's three mistakes.

> <font color='purple'>**3. Is it looking at the vehicle?**</font>

Yes. The three second-layer filters we opened respond most to wheels, windows and body panels (Topic 4).

### <font color='green'>Outcome</font>

| | Dense network | CNN |
|:--|:-:|:-:|
| Weights | 98,435 | 3,123 |
| Accuracy on training photos | 0.933 | 0.981 |
| Accuracy on 45 new photos | 0.733 | 0.933 |
| Trucks named correctly | 6 of 15 | 13 of 15 |
| What one unit looks at | The whole photo at once | A small patch, repeated everywhere |

> <font color='green'>**Therefore,**</font> a network recognises a truck in different spots when small filters scan the whole photo, so few weights and few photos are enough here, and its feature maps show us what it looks for. The trade-off: 3 of 42 honest drivers would still be stopped, so a flag should mean "a person checks", never "fine the driver". Real camera photos are also far messier than these drawings, so the model must be tested on real ones first.

> <font color="red">**🎯 Instructor Note**</font> Reveal the poll: B, small filters that slide over the photo. A adds weights to a network that already has too many for 105 photos.

### <font color='green'>Summary</font>

| Learning objective | Takeaway |
|:--|:--|
| What makes CNNs special | The same small filter scans every position, so a pattern is found wherever it stands, with few weights. |
| Build a CNN in Keras | `Conv2D` finds patterns, `MaxPooling2D` shrinks the maps, `Flatten` and `Dense` decide the class. |
| Train and evaluate | 105 training photos gave 0.933 on 45 unseen ones; the confusion matrix shows which classes still get mixed up. |
| Visualise feature maps | A second model that stops at the first layer gives one picture per filter. |
| Describe what filters detect | Ours became edge filters, a red detector and brightness filters; one stayed dead. |
| Deeper layers | The second layer sees 8 × 8 pixels and combines edges and colours into wheels and windows. |
| **Practical value** | You can build a small image classifier for parts, products or vehicles, and open it up to check that it looks at the right thing. |

---

# <font color='red'>Launch the Feedback Poll</font>

> <font color="red">**🎯 Instructor Note**</font> Reminder: launch the feedback poll now to collect learner feedback.
