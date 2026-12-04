# <font color='#1d4ed8'>Lecture Script: What Are Neural Networks? Intuition and Structure</font>

---

## <font color='blue'>Agenda</font>

The lecture runs as four topics. Each topic ends with a quiz.

| Topic | What we do | Learning objectives covered | Minutes |
|:-:|:--|:--|:-:|
| 1 | Build one artificial neuron and see where it stops | Understand what a neural network is using the analogy of connected neurons in the brain | 25 |
| 2 | Wire three neurons into a network and name every part | identify the key building blocks - input layer, hidden layers, output layer, and activation functions - from a visual diagram | 30 |
| 3 | Plot the three activation functions and see why ReLU wins | Plot the ReLU, sigmoid, and tanh activation functions side by side using Matplotlib in Google Colab; understand in plain terms what each one does to a number passing through it - ReLU zeroes out negatives, sigmoid squashes to 0 to 1, tanh squashes to -1 to 1 - and understand why ReLU is the most commonly used one in hidden layers today | 35 |
| 4 | Scale the same idea up to photos and the next word | relate neural networks to everyday tasks like recognising photos or predicting the next word in a sentence | 20 |
| — | Closing: Outcome & Summary | | 10 |
| | **Total** | | **120** |

> <font color="red">**🎯 Instructor Note**</font> Pace: Topics 2 and 3 carry the session; spend the time on reading the diagram and on the "no activation" result. Topic 4 is counting and mapping, so keep it brisk.

---

## <font color='blue'>Scenario</font>

A Zepto-style quick-commerce app asks every delivery partner to take a photo at the customer's door before marking an order "delivered". When a customer says "it never came", the support team opens that photo.

At 11 pm on a Friday, a customer in a dim apartment stairwell raises exactly that complaint. The support agent opens the proof photo: it is almost black. The next complaint, from a sunny balcony, opens a photo that is almost pure white. Neither photo proves anything, and the app pays a refund each time.

The team now wants the app to check each photo **the moment it is taken**, and ask the partner to retake it if it is unusable. They have 120 past photos, each with two numbers measured by the camera app and a reviewer's verdict:

- **brightness**: the average pixel value, from 0 (black) to 255 (white)
- **sharpness**: a blur score, from 0 (very blurry) to 100 (crisp)
- **usable**: 1 if a reviewer accepted the photo, 0 if not

> <font color="red">**🎯 Instructor Note**</font> The company is only the setting; `delivery_photos.csv` (120 rows) is invented for teaching. Outputs below came from NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1 and Matplotlib 3.11.2; ask learners to upload the file to Colab before Topic 1.

---

## <font color='blue'>Problem Statement</font>

Last quarter, an analyst built a quick photo checker: one formula that adds up brightness and sharpness with a weight on each and squashes the total into a score from 0 to 1. It approved 68 of the 120 photos. But 13 of the 18 glare-washed photos sailed through, and so did dark photos that happened to be sharp. Every one of those became a refund the app could not contest. The analyst tried other weights, yet every version either passed the glare photos or blocked good ones.

> <font color='purple'>**Why can't one formula tell a usable photo from one that is too dark or too bright, and how does a small network of simple "neurons" do it?**</font>

> <font color="red">**🎯 Instructor Note**</font> Poll: "To fix the checker, would you A) add more weight to brightness, B) add more photos, C) combine several small checks, each looking for one problem, D) the photos are too varied to check automatically?" Give learners 30 seconds to respond in chat. Reveal the answer in the Closing.

---

## <font color='blue'>What We Will Use</font>

No new library today: NumPy, pandas, scikit-learn and Matplotlib from earlier sessions, used in Google Colab to build a neural network by hand.

| Topic | Tools | In one line |
|:-:|:--|:--|
| 1 | `pd.read_csv`, NumPy `@` (weighted sum), `max(0, z)`, `LogisticRegression` | Build one neuron, then fit the best single neuron to all 120 photos |
| 2 | NumPy arrays for weights and biases, a `network()` function | Wire input, hidden and output layers and run a photo through them |
| 3 | `np.maximum`, `np.exp`, `np.tanh`, `plt.subplots` | Draw ReLU, sigmoid and tanh, and test the network without them |
| 4 | Multiplication, `argmax` | Count the inputs of a real photo and pick the next word from output scores |

---

## <font color='blue'>How: Walking Through the Photo Checker</font>

```mermaid
flowchart LR
    A["Topic 1<br>One neuron"] --> B["Topic 2<br>Layers of neurons"]
    B --> C["Topic 3<br>Activation functions"]
    C --> D["Topic 4<br>Photos and next words"]
    D --> E["Closing<br>Which checker ships"]
    style A fill:#2563eb,stroke:#1e3a8a,color:#ffffff
    style B fill:#16a34a,stroke:#14532d,color:#ffffff
    style C fill:#b45309,stroke:#78350f,color:#ffffff
    style D fill:#7c3aed,stroke:#4c1d95,color:#ffffff
    style E fill:#dc2626,stroke:#7f1d1d,color:#ffffff
```

---

## <font color='blue'>Topic 1: One Artificial Neuron</font> `25 min`

> <font color='purple'>**The brain recognises a dark photo instantly. What is the smallest piece of that ability we can copy in code?**</font>

Last session you finished the full machine learning module. Two tools from it return today. In linear regression, each feature got a coefficient, a weight that says how hard it pulls the prediction. In logistic regression, that weighted total went through an S-shaped sigmoid curve to become a score between 0 and 1. A neuron is built from exactly those two pieces.

### <font color='green'>Example: Build a "too dark" neuron</font>

> <font color='purple'>**How does a brain cell decide to fire, and what does the same decision look like in code?**</font>

#### <font color='#c2410c'>Logic Explanation</font>

| Brain neuron | Artificial neuron | In our photo checker |
|:--|:--|:--|
| Dendrites receive signals from other cells | **Inputs** $x_1, x_2$ | Brightness and sharpness |
| Some connections are stronger than others | **Weights** $w_1, w_2$ | How much each input matters to this check |
| The cell body adds up what arrives | **Weighted sum plus bias** $z$ | One total; the bias shifts where the line falls |
| The cell fires only if the total is high enough | **Activation function** | Pass $z$ on if it is positive, else 0 |
| The axon carries the signal to the next cells | **Output** | Sent on to the next neuron |

$$\boxed{\text{output} = f(w_1 x_1 + w_2 x_2 + b)}$$

The analogy is loose: a real brain cell is far more complex. What carries over is the idea of many simple units, each adding up weighted signals and deciding whether to pass them on. A **neural network** is many of these units connected together.

**Predict before running: What will happen?** The neuron below has weight $-10$ on brightness, $0$ on sharpness and bias $2.35$. Which photo makes it fire: the black one (0, 55) or the bright, crisp one (145, 89)?

> <font color="red">**🎯 Instructor Note**</font> Expected: only the black photo fires. Common wrong guess: "the bright one, because its numbers are bigger", which misses that the weight is negative.

```python
import pandas as pd
df = pd.read_csv("delivery_photos.csv")
print(df.shape)
print(df.head(4))
print(df["usable"].value_counts())
print(df.loc[df["photo_id"].isin(["PH1115", "PH1052"])])
```

**Output**

```
(120, 4)
  photo_id  brightness  sharpness  usable
0   PH1001         191         31       0
1   PH1002         208         41       0
2   PH1003         201         75       0
3   PH1004         183          8       0
usable
1    61
0    59
Name: count, dtype: int64
    photo_id  brightness  sharpness  usable
51    PH1052         145         89       1
114   PH1115           0         55       0
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 1–3** Load the 120 photos: an ID, the two camera numbers and the reviewer's verdict.
- **Line 5** 61 usable and 59 unusable, close to half and half.
- **Line 6** The two photos we test: PH1115 is pitch black (brightness 0); PH1052 is a clear, well-lit photo.

```python
import numpy as np
def neuron(x, w, bias):
    z = x @ w + bias          # weighted sum + bias
    return max(0, z)          # fire only if the total is above 0
w_dark, b_dark = np.array([-10, 0]), 2.35
for b, s in [(0, 55), (145, 89)]:
    x = np.array([b / 255, s / 100])
    print(b, s, "->", round(neuron(x, w_dark, b_dark), 2))
```

**Output**

```
0 55 -> 2.35
145 89 -> 0
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 3** `x @ w` is the weighted sum from linear regression: $w_1 x_1 + w_2 x_2$, then the bias is added.
- **Line 4** The activation: pass the total on if it is positive, otherwise send 0. The neuron stays silent.
- **Line 5** Weight $-10$ on brightness: the brighter the photo, the lower the total. Weight 0 on sharpness: this neuron ignores blur.
- **Line 7** Both inputs are scaled to 0–1 by dividing by their maximum, the same min-max idea as in the preprocessing session.
- **Output** Black photo: $z = -10 \times 0 + 0 \times 0.55 + 2.35 = 2.35$, so it fires. Bright photo: $z = -10 \times 0.569 + 2.35 = -3.34$, so it outputs 0.

> <font color='green'>**Result**</font> One neuron = weighted sum + bias + an activation that decides whether to pass the signal on. This one fires only when brightness is below $2.35 / 10 = 0.235$, which is $0.235 \times 255 \approx 60$ on the camera's scale.

<p align="center"><img src="images/01_photos_scatter.png" alt="Scatter plot of 120 photos, brightness on the x-axis from 0 to 255 and sharpness on the y-axis from 0 to 100; usable photos in blue fill a middle band between brightness 60 and 200 above sharpness 40; unusable photos in orange sit to the left (too dark), to the right (too bright) and below (too blurry)" width="900"></p>

### <font color='green'>Extending it: The best one neuron can do</font>

> <font color='purple'>**If we let the computer choose one neuron's weights from all 120 photos, how good can it get?**</font>

One neuron with a sigmoid activation is exactly the logistic regression you trained in the classification session. So we can fit it with `LogisticRegression`.

> <font color="red">**🎯 Instructor Note**</font> Ask: "Look at the scatter plot. Can one straight line put all the blue dots on one side?" Expected: no; the blue band has orange on both its left and right.

```python
from sklearn.linear_model import LogisticRegression
X = df[["brightness", "sharpness"]] / [255, 100]
y = df["usable"]
one = LogisticRegression().fit(X, y)
print("weights:", one.coef_.round(2), "bias:", one.intercept_.round(2))
print("right on:", round(one.score(X, y), 3))
print("photos it approves:", one.predict(X).sum())
```

**Output**

```
weights: [[0.38 2.52]] bias: [-1.66]
right on: 0.675
photos it approves: 68
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** The same scaling as before, now for all 120 photos.
- **Line 4** Fits one neuron: two weights and a bias.
- **Line 5** Sharpness gets weight 2.52; brightness only 0.38. One neuron cannot say "middle brightness is good", so it nearly gives up on brightness.
- **Line 6** Right on 67.5% of the photos it learned from, which is 81 of 120.

<p align="center"><img src="images/02_one_neuron_line.png" alt="The same scatter plot with one slightly sloping straight line across it near sharpness 55 to 66; everything above the line is shaded as approved, which includes the sharp orange photos on the far left and far right" width="900"></p>

> <font color='green'>**Result**</font> A single neuron can only cut the photos with **one straight line**. Usable photos sit in a band with bad photos on both sides, so no single line can fence them in. This is the analyst's checker from the Problem Statement.

### <font color='purple'>Quiz 1</font>

**Question:** A neuron has weight $-10$ on brightness, $0$ on sharpness, bias $2.35$, and passes on $z$ only if it is positive. A photo has scaled brightness $0.2$ and scaled sharpness $0.7$. What does the neuron output?

**Options:**
- A) 0
- B) 0.35
- C) 2.35
- D) −0.35

**Correct Answer:** B

**Explanation:**
- **A)** Wrong: $z = -2 + 2.35 = 0.35$ is positive, so the neuron fires.
- **B)** Correct: $-10 \times 0.2 + 0 \times 0.7 + 2.35 = 0.35$, and a positive total is passed on.
- **C)** Wrong: that is the bias alone; the brightness term $-2$ was left out.
- **D)** Wrong: the sign was flipped; also, a negative total would be sent on as 0, never as a negative number.

---

## <font color='blue'>Topic 2: Layers of Neurons</font> `30 min`

> <font color='purple'>**One neuron draws one line. What if three neurons each watch for one problem, and a fourth neuron listens to all three?**</font>

### <font color='green'>Example: Read the network diagram</font>

> <font color='purple'>**Which part of this diagram is the input layer, which is hidden, which is the output, and where are the activation functions?**</font>

<p align="center"><img src="images/03_network_diagram.png" alt="Network diagram with three columns: input layer with 2 blue neurons (brightness divided by 255, sharpness divided by 100); hidden layer with 3 green neurons labelled too dark (bias 2.35), too bright (bias minus 7.85) and too blurry (bias 4.0), each marked ReLU; output layer with 1 purple neuron labelled usable (bias 3.0) marked sigmoid. Solid lines carry weights minus 10 and plus 10 from brightness, minus 10 from sharpness, and minus 40 from each hidden neuron to the output; grey dashed lines carry weight 0" width="900"></p>

#### <font color='#c2410c'>Logic Explanation</font>

| Building block | In the diagram | What it does |
|:--|:--|:--|
| **Input layer** | 2 blue circles | Holds the raw numbers. It does no calculation. |
| **Hidden layer** | 3 green circles | Neurons the user never sees. Each one learns to spot one pattern: too dark, too bright, too blurry. |
| **Output layer** | 1 purple circle | Combines the hidden neurons into the final answer: is the photo usable? |
| **Weights** | Numbers on the lines | Each neuron is linked to every neuron in the next layer. Weight 0 means "ignore this input". |
| **Bias** | Number inside each neuron | Shifts the point at which the neuron starts to fire. |
| **Activation function** | Word under each neuron | ReLU in the hidden layer, sigmoid at the output to give a 0–1 score. |

Here the weights were chosen by hand so that every number can be read. In practice, a network finds its own weights from data.

**Predict before running: What will happen?** How many numbers (weights plus biases) does it take to describe this network?

> <font color="red">**🎯 Instructor Note**</font> Expected: 13. Common wrong guess: 9, counting only the lines and forgetting one bias per neuron.

```python
W1 = np.array([[-10, 10,   0],      # brightness -> dark, bright, blurry
               [  0,  0, -10]])     # sharpness  -> dark, bright, blurry
b1 = np.array([2.35, -7.85, 4.0])   # one bias per hidden neuron
W2 = np.array([-40, -40, -40])      # hidden -> output
b2 = 3.0
print("input -> hidden:", W1.size + b1.size, "numbers")
print("hidden -> output:", W2.size + 1, "numbers")
```

**Output**

```
input -> hidden: 9 numbers
hidden -> output: 4 numbers
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 1–2** A 2 × 3 table of weights: one row per input, one column per hidden neuron. The zeros are the dashed grey lines.
- **Line 3** One bias per hidden neuron. "Too bright" fires above $7.85 / 10 = 0.785$, which is about 200 on the camera's scale.
- **Line 4** Each hidden neuron has weight $-40$ into the output: any warning pulls the "usable" score down hard.
- **Lines 6–7** $2 \times 3 + 3 = 9$ and $3 \times 1 + 1 = 4$, so 13 numbers describe the whole network.

> <font color='green'>**Result**</font> Every layer of connections is a table of weights plus one bias per receiving neuron. Count them as $(\text{inputs} \times \text{neurons}) + \text{neurons}$, layer by layer.

### <font color='green'>Extending it: Send four photos through the network</font>

> <font color='purple'>**What does each hidden neuron say about a blurry photo, a good photo, a glare photo and a black photo?**</font>

> <font color="red">**🎯 Instructor Note**</font> Before running, ask learners which hidden neuron should fire for each photo. Expected: blurry, none, bright, dark.

```python
relu = lambda z: np.maximum(0, z)
sigmoid = lambda z: 1 / (1 + np.exp(-z))
def network(X):
    hidden = relu(X @ W1 + b1)
    return hidden, sigmoid(hidden @ W2 + b2)
pick = df["photo_id"].isin(["PH1115", "PH1092", "PH1005", "PH1052"])
hidden, score = network(X[pick].to_numpy())
print(df.loc[pick, "photo_id"].tolist())
print(hidden.round(2)); print(score.round(3))
```

**Output**

```
['PH1005', 'PH1052', 'PH1092', 'PH1115']
[[0.   0.   2.8 ]
 [0.   0.   0.  ]
 [0.   2.15 0.  ]
 [2.35 0.   0.  ]]
[0.    0.953 0.    0.   ]
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** ReLU, the hidden layer's activation: negatives become 0, positives pass through.
- **Line 2** Sigmoid, the same S-curve as logistic regression, for the output score.
- **Line 4** Input layer to hidden layer: weighted sums, biases, then ReLU for all three neurons at once.
- **Line 5** Hidden layer to output layer: one weighted sum, one bias, then sigmoid.
- **Output, hidden** Rows are the photos and columns are dark, bright and blurry. PH1005 (brightness 92, sharpness 12) fires only "blurry" (2.8); PH1052 fires nothing; PH1092 (brightness 255) fires "bright" (2.15); PH1115 (brightness 0) fires "dark" (2.35).
- **Output, score** Only PH1052 scores above 0.5. With no warnings, its output is $\text{sigmoid}(3) = 0.953$.

> <font color='green'>**Result**</font> Each hidden neuron became a specialist, and the output neuron only had to ask "did anyone raise a warning?". That is what the hidden layer adds.

### <font color='green'>Extending it: Check all 120 photos</font>

> <font color='purple'>**How many photos does the hand-built network get right, and which ones does it miss?**</font>

```python
hidden, score = network(X.to_numpy())
pred = (score >= 0.5).astype(int)
print("right on:", round((pred == y).mean(), 3))
print(df[pred != y])
```

**Output**

```
right on: 0.983
    photo_id  brightness  sharpness  usable
2     PH1003         201         75       0
117   PH1118          59         80       0
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** The 0.5 threshold from logistic regression turns the score into a yes or no.
- **Line 3** Right on 118 of 120 photos, against 81 for one neuron.
- **Line 4** The two misses sit one unit outside the reviewer's limits of 60 and 200. A neuron that just barely fires sends a tiny warning of about 0.03. Times $-40$, that lowers the output total from 3 to about 1.6, still above 0, so the score stays above 0.5.

> <font color='green'>**Result**</font> Three hidden neurons and one output neuron fence in the middle band. The only mistakes are photos right on the border.

> <font color='#b45309'>**Common mistake**</font> Calling the input layer "the first hidden layer". The input layer only holds numbers; the hidden layers are the ones between input and output that calculate.

### <font color='purple'>Quiz 2</font>

**Question:** A diagram shows 4 input neurons, two hidden layers of 5 neurons each, and 2 output neurons, with every neuron connected to every neuron in the next layer. How many weights and biases does the network have?

**Options:**
- A) 16
- B) 55
- C) 71
- D) 67

**Correct Answer:** D

**Explanation:**
- **A)** Wrong: $4 + 5 + 5 + 2 = 16$ counts neurons, not connections.
- **B)** Wrong: $20 + 25 + 10 = 55$ counts the weights but forgets one bias per hidden and output neuron.
- **C)** Wrong: that adds a bias to the 4 input neurons too; the input layer does no calculation, so it has none.
- **D)** Correct: $(4 \times 5 + 5) + (5 \times 5 + 5) + (5 \times 2 + 2) = 25 + 30 + 12 = 67$.

---

## <font color='blue'>Topic 3: Activation Functions</font> `35 min`

> <font color='purple'>**The hidden neurons used ReLU and the output used sigmoid. What do these functions actually do to a number, and do we even need them?**</font>

In the Sensors and Activation masterclass you met ReLU, sigmoid, tanh and softmax by name. Today we draw them and test what happens to our network without them.

### <font color='green'>Example: Plot ReLU, sigmoid and tanh side by side</font>

> <font color='purple'>**What shape does each function give a number between −6 and 6?**</font>

**Predict before running: What will happen?** Which of the three curves can output a negative number?

> <font color="red">**🎯 Instructor Note**</font> Expected: only tanh. Common wrong guess: ReLU, because it "keeps" the input.

```python
import matplotlib.pyplot as plt
z = np.linspace(-6, 6, 200)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, (name, f) in zip(axes, [("ReLU", relu), ("Sigmoid", sigmoid), ("Tanh", np.tanh)]):
    ax.plot(z, f(z), linewidth=2)
    ax.set_title(name); ax.axhline(0, color="grey"); ax.grid(True)
plt.show()
```

**Output**

<p align="center"><img src="images/04_activation_curves.png" alt="Three side-by-side line charts for inputs from minus 6 to 6: ReLU is flat at 0 for negative inputs and a straight line rising to 6 for positive inputs; sigmoid is an S-curve from 0 to 1 crossing 0.5 at input 0; tanh is a steeper S-curve from minus 1 to 1 crossing 0 at input 0" width="900"></p>

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** 200 evenly spaced inputs from −6 to 6.
- **Line 3** `plt.subplots(1, 3)` puts three charts in one row, as you did in the Matplotlib session.
- **Line 4** Loops over the three functions: `relu` and `sigmoid` defined in Topic 2, and NumPy's built-in `np.tanh`.
- **Line 6** A grey line at 0 makes it easy to see which curves go below zero.

| Function | Formula | What it does to a number | Output range |
|:--|:--|:--|:-:|
| **ReLU** | $\max(0, z)$ | Zeroes out negatives; passes positives unchanged | $0$ to $\infty$ |
| **Sigmoid** | $\dfrac{1}{1 + e^{-z}}$ | Squashes any number into 0 to 1; 0 becomes 0.5 | $0$ to $1$ |
| **Tanh** | $\dfrac{e^{z} - e^{-z}}{e^{z} + e^{-z}}$ | Squashes any number into −1 to 1; 0 stays 0 | $-1$ to $1$ |

> <font color='green'>**Result**</font> ReLU is two straight pieces with a bend at 0. Sigmoid and tanh are S-curves that flatten out at both ends.

### <font color='green'>Extending it: The same four numbers through each function</font>

> <font color='purple'>**What do −3, 0, 2 and 8 become?**</font>

> <font color="red">**🎯 Instructor Note**</font> Ask learners to fill in the ReLU column in chat before running. Give learners 30 seconds to respond in chat.

```python
print(f"{'z':>4} {'ReLU':>6} {'Sigmoid':>8} {'Tanh':>7}")
for v in [-3, 0, 2, 8]:
    print(f"{v:>4} {relu(v):>6} {sigmoid(v):>8.3f} {np.tanh(v):>7.3f}")
```

**Output**

```
   z   ReLU  Sigmoid    Tanh
  -3      0    0.047  -0.995
   0      0    0.500   0.000
   2      2    0.881   0.964
   8      8    1.000   1.000
```

#### <font color='#c2410c'>Code Explanation</font>

- **Row −3** ReLU zeroes it; sigmoid gives a small positive score (0.047); tanh gives almost −1.
- **Row 0** Sigmoid sits at its middle, 0.5, the default threshold you used in logistic regression; tanh sits at 0.
- **Row 8** ReLU keeps 8; sigmoid and tanh both round to 1.000, so they can no longer tell 8 apart from 80.

> <font color='green'>**Result**</font> Sigmoid suits an output that must be a 0–1 score, which is why our output neuron uses it. ReLU keeps the size of a positive signal, so a "very dark" photo raises a bigger warning than a "slightly dark" one.

### <font color='green'>Extending it: Remove the activation from the hidden layer</font>

> <font color='purple'>**What if the hidden neurons just passed on their weighted sums, with no ReLU?**</font>

> <font color="red">**🎯 Instructor Note**</font> Poll the room: "better, same or worse than 118 of 120?" Most say "about the same". The real answer surprises them.

```python
plain = X.to_numpy() @ W1 + b1          # hidden layer with no activation
print(plain[[0, 1]].round(2), plain[[0, 1]].sum(axis=1).round(2))
score_plain = sigmoid(plain @ W2 + b2)
print("photos approved:", (score_plain >= 0.5).sum())
print("right on:", round(((score_plain >= 0.5) == y).mean(), 3))
```

**Output**

```
[[-5.14 -0.36  0.9 ]
 [-5.81  0.31 -0.1 ]] [-4.6 -5.6]
photos approved: 120
right on: 0.508
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** The same weights and biases, but no ReLU: negative totals are passed on as they are.
- **Line 2** For the first two photos, the dark and bright neurons now send large negative numbers. Added up, brightness cancels: $(-10b + 2.35) + (10b - 7.85) + (-10s + 4) = -10s - 1.5$.
- **Line 3** The output neuron receives $3 - 40 \times (-10s - 1.5) = 63 + 400s$, which is always positive.
- **Line 4** So every one of the 120 photos is approved.
- **Line 5** 61 of 120 right: only the photos that really were usable.

#### <font color='#c2410c'>Logic Explanation</font>

Without an activation, each layer is a weighted sum, and a weighted sum of weighted sums is still one weighted sum. However many layers you stack, the network collapses into one straight line. The bend in ReLU at 0 lets "too dark" stay silent on bright photos instead of cancelling "too bright".

> <font color='green'>**Result**</font> Activation functions are what make extra neurons worth having. Without them, the hidden layer added nothing and the checker approved all 120 photos.

### <font color='green'>Extending it: Why ReLU is the usual choice for hidden layers</font>

> <font color='purple'>**Sigmoid and tanh also bend. Why do most networks today use ReLU in their hidden layers?**</font>

When a network learns, it adjusts each weight according to how much the output moves when that neuron's input moves a little. That is the **slope** of the activation curve. We can measure it by nudging the input by 0.01.

```python
step = 0.01
print(f"{'z':>4} {'ReLU':>6} {'Sigmoid':>8} {'Tanh':>7}")
for v in [0.5, 2, 5]:
    slopes = [(f(v + step) - f(v)) / step for f in (relu, sigmoid, np.tanh)]
    print(f"{v:>4} {slopes[0]:>6.2f} {slopes[1]:>8.3f} {slopes[2]:>7.3f}")
```

**Output**

```
   z   ReLU  Sigmoid    Tanh
 0.5   1.00    0.235   0.783
   2   1.00    0.105   0.070
   5   1.00    0.007   0.000
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 4** Rise over run: how much each function's output changes when its input grows by 0.01.
- **Output** ReLU's slope stays 1 for every positive input. Sigmoid's slope is never more than 0.25 and almost vanishes by $z = 5$; tanh flattens even faster.

#### <font color='#c2410c'>Logic Explanation</font>

| Reason | ReLU | Sigmoid and tanh |
|:--|:--|:--|
| The learning signal through many layers | Slope 1 for positive inputs, so the signal keeps its size layer after layer | Slopes below 1 are multiplied layer after layer: $0.25^{10} \approx 0.000001$, so early layers barely learn |
| Cost to calculate | One comparison: $\max(0, z)$ | Needs exponentials |
| Weak spot | Slope 0 for negative inputs, so a neuron stuck below 0 stops learning | Flat at both ends |

> <font color='green'>**Result**</font> ReLU is cheap and keeps the learning signal alive through many hidden layers, so it is the default in hidden layers. Sigmoid stays useful at the output when the answer is a 0–1 score.

> <font color='#b45309'>**Common mistake**</font> Thinking ReLU "does nothing" because it returns positive numbers unchanged. Its whole value is the bend at 0, as the no-activation test just showed.

### <font color='purple'>Quiz 3</font>

**Question:** A network with 20 hidden layers uses sigmoid in every hidden layer, and its early layers barely change during learning. Switching the hidden layers to ReLU fixes it. Why?

**Options:**
- A) ReLU's slope stays 1 for positive inputs, so the learning signal does not shrink as it passes back through 20 layers
- B) ReLU squashes every output into 0 to 1, which keeps the numbers small
- C) ReLU removes the need for weights in the hidden layers
- D) ReLU is a smoother curve than sigmoid, so it can bend into more shapes

**Correct Answer:** A

**Explanation:**
- **A)** Correct: sigmoid's slope is at most 0.25, and multiplying 20 such slopes shrinks the signal to almost nothing.
- **B)** Wrong: that describes sigmoid; ReLU has no upper limit (8 stayed 8).
- **C)** Wrong: every neuron still has weights and a bias; the activation is applied after the weighted sum.
- **D)** Wrong: ReLU is two straight pieces with a sharp bend; sigmoid is the smooth one.

---

## <font color='blue'>Topic 4: From Photo Checks to Everyday AI</font> `20 min`

> <font color='purple'>**Our network read 2 numbers about a photo. How does the same structure recognise what is in a photo, or guess your next word?**</font>

### <font color='green'>Example: A real photo as an input layer</font>

> <font color='purple'>**If every pixel becomes one input neuron, how big is the input layer?**</font>

A grey image stores one number per pixel. A colour image stores three: red, green and blue. Instead of our 2 summary numbers, a photo-recognition network takes every one of them.

**Predict before running: What will happen?** Guess the number of inputs for a 224 × 224 colour photo.

> <font color="red">**🎯 Instructor Note**</font> Expected: 150,528. Most learners guess about 50,000, forgetting the 3 colour channels.

```python
photos = {"Digit scan, 28x28, grey": (28, 28, 1),
          "Thumbnail, 64x64, colour": (64, 64, 3),
          "Phone photo, 224x224, colour": (224, 224, 3)}
for name, (h, w, c) in photos.items():
    inputs = h * w * c
    print(f"{name:30} {inputs:>7,} inputs  {inputs * 128:>12,} weights into 128 hidden neurons")
```

**Output**

```
Digit scan, 28x28, grey            784 inputs       100,352 weights into 128 hidden neurons
Thumbnail, 64x64, colour        12,288 inputs     1,572,864 weights into 128 hidden neurons
Phone photo, 224x224, colour   150,528 inputs    19,267,584 weights into 128 hidden neurons
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 1–3** Height, width and number of colour channels for three images.
- **Line 5** Input neurons = height × width × channels.
- **Line 6** The weights from that input layer to a first hidden layer of 128 neurons, using the counting rule from Topic 2 (biases not included).

> <font color='green'>**Result**</font> The structure is identical to our photo checker: input layer, hidden layers with ReLU, output layer. Only the sizes grow, from 2 inputs to 150,528. The hidden neurons again become specialists, spotting edges, colours and shapes instead of "too dark".

### <font color='green'>Extending it: Predicting the next word</font>

> <font color='purple'>**A keyboard suggests "delivered" after "Your order has been …". What does its output layer look like?**</font>

The previous words go in as numbers. The output layer has **one neuron per word the keyboard knows**, and each gives a score. The suggestion is the word with the highest score. The scores below are made up to show the idea with 5 words.

```python
vocab = np.array(["delivered", "late", "photo", "door", "cancelled"])
scores = np.array([2.1, 0.4, -0.5, 1.2, 0.3])   # output layer, one score per word
print("Your order has been ...", vocab[scores.argmax()])
print(vocab[scores.argsort()[::-1]])
```

**Output**

```
Your order has been ... delivered
['delivered' 'door' 'late' 'cancelled' 'photo']
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** Five output neurons, one score each.
- **Line 3** `argmax` picks the position of the highest score: "delivered".
- **Line 4** Sorted from highest to lowest: the top three are what a keyboard shows above the keys.

| Everyday task | Input layer | Hidden layers | Output layer |
|:--|:--|:--|:--|
| Our photo checker | 2 numbers: brightness, sharpness | 3 ReLU neurons | 1 neuron: usable score |
| Recognising photos | One neuron per pixel value (150,528 for a phone photo) | Many layers that spot edges, then shapes, then objects | One neuron per object type |
| Predicting the next word | The previous words, turned into numbers | Many layers | One neuron per word in the vocabulary |

> <font color='green'>**Result**</font> Photo recognition and next-word prediction use the same building blocks as our checker. What changes is what goes in, what comes out, and how many neurons sit in between.

### <font color='purple'>Quiz 4</font>

**Question:** A grocery app wants a network that looks at 32 × 32 colour photos of products and says which of 10 product types it is. How many input neurons and output neurons does it need?

**Options:**
- A) 1,024 inputs, 10 outputs
- B) 3,072 inputs, 1 output
- C) 3,072 inputs, 10 outputs
- D) 10 inputs, 3,072 outputs

**Correct Answer:** C

**Explanation:**
- **A)** Wrong: $32 \times 32 = 1{,}024$ forgets the 3 colour channels.
- **B)** Wrong: one output neuron gives one score; choosing among 10 types needs one score per type.
- **C)** Correct: $32 \times 32 \times 3 = 3{,}072$ pixel values in, one neuron per product type out.
- **D)** Wrong: inputs and outputs are swapped.

---

## <font color='blue'>Closing: Outcome & Summary</font> `10 min`

Back to the analyst's checker, which let 13 glare photos through.

> <font color='purple'>**1. Why did the analyst's one formula fail?**</font>

It was one neuron, and one neuron draws one straight line (Topic 1). Usable photos sit in a middle band, so no single line can separate them.

> <font color='purple'>**2. What did the network add, and what made it work?**</font>

A hidden layer of three specialists, each watching for one problem, and an output neuron that listens to them (Topic 2). The ReLU bend is what stops the specialists cancelling each other out (Topic 3).

```python
results = {"One neuron (logistic regression)": one.predict(X),
           "3 hidden neurons, no activation": (score_plain >= 0.5).astype(int),
           "3 hidden neurons with ReLU": pred}
for name, p in results.items():
    print(f"{name:34} right on {(p == y).sum():>3}/120  approved {p.sum():>3}  glare approved {p[df['brightness'] > 200].sum():>2}")
```

**Output**

```
One neuron (logistic regression)   right on  81/120  approved  68  glare approved 13
3 hidden neurons, no activation    right on  61/120  approved 120  glare approved 18
3 hidden neurons with ReLU         right on 118/120  approved  63  glare approved  1
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** The single fitted neuron (Topic 1).
- **Line 2** The network with its hidden activation removed (Topic 3).
- **Line 3** The full network: input, hidden with ReLU, output with sigmoid (Topics 2 and 3).
- **Line 5** For each checker: correct verdicts, total approvals, and how many of the 18 photos brighter than 200 it let through.

<p align="center"><img src="images/05_outcome.png" alt="Three scatter plots of the 120 photos with the approved area shaded: one neuron shades everything above a sloping line and is right on 81 of 120; the network without activation shades the whole chart and is right on 61 of 120; the network with ReLU shades only the rectangle between brightness 60 and 200 above sharpness 40 and is right on 118 of 120" width="900"></p>

> <font color='purple'>**3. Where else does this shape appear?**</font>

Everywhere a photo is recognised or a next word is suggested: the same layers, with far more inputs and outputs (Topic 4).

### <font color='green'>Outcome</font>

| | One neuron | Network, no activation | Network with ReLU |
|:--|:-:|:-:|:-:|
| Right on (of 120) | 81 | 61 | 118 |
| Glare photos approved (of 18) | 13 | 18 | 1 |
| Shape it can draw | One straight line | One straight line | A fenced-in band |

> <font color='green'>**Therefore,**</font> the photo check needs a hidden layer of small specialist neurons with ReLU, plus a sigmoid output: it is right on 118 of 120 photos and lets 1 glare photo through instead of 13. The trade-off is that photos right on the border (brightness 59 or 201) can still slip past, so the app should still let support staff review disputed photos.

> <font color="red">**🎯 Instructor Note**</font> Reveal the poll: C, combine several small checks. A cannot work, since one neuron draws one line however it is weighted; B gives more photos but still one line.

### <font color='green'>Summary</font>

| Learning objective | Takeaway |
|:--|:--|
| What a neural network is (brain analogy) | A neuron adds weighted inputs and a bias, then an activation decides what to pass on; a network is many of them connected. |
| Building blocks from a diagram | Input layer holds the numbers, hidden layers calculate patterns, the output layer gives the answer; weights sit on the lines, a bias in each neuron, an activation under each. |
| ReLU, sigmoid and tanh | ReLU zeroes negatives, sigmoid squashes to 0–1, tanh squashes to −1 to 1. ReLU is cheap and keeps its slope at 1, so it is the default in hidden layers. |
| Everyday tasks | Photo recognition uses one input per pixel value and one output per object type; next-word prediction uses one output per word. Same blocks, bigger sizes. |
| **Practical value** | You can now read any network diagram, count its weights, say what each layer does, and explain why it needs activation functions. |

---

# <font color='red'>Launch the Feedback Poll</font>

> <font color="red">**🎯 Instructor Note**</font> Reminder: launch the feedback poll now to collect learner feedback.
