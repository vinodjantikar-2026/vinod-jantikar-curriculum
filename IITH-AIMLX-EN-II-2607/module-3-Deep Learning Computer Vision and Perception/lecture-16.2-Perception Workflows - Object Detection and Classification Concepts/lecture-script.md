# <font color='#1d4ed8'>Lecture Script: Perception Workflows - Object Detection and Classification Concepts</font>

---

## <font color='blue'>Agenda</font>

The lecture runs as four topics. Each topic ends with a quiz.

| Topic | What we do | Learning objectives covered | Minutes |
|:-:|:--|:--|:-:|
| 1 | Ask one frame three questions | Understand the difference between image classification (what is this?), object detection (where is it?), and segmentation (outline the object) | 25 |
| 2 | Turn a classifier into a detector | recognise common approaches used in visual perception pipelines | 35 |
| 3 | Turn boxes into a driving decision | connect computer vision model outputs to how an intelligent system understands its surroundings using Google Colab examples | 25 |
| 4 | Borrow a model trained by others | Load a pre-trained Keras image classification model (such as MobileNet) in Google Colab and run inference on a new image you provide; observe the top predictions and confidence scores; understand at a concept level that this model was trained on millions of images and you are reusing its learned knowledge without any training - your first encounter with transfer learning | 25 |
| — | Closing: Outcome & Summary | | 10 |
| | **Total** | | **120** |

> <font color="red">**🎯 Instructor Note**</font> Pace: Topic 2 carries the session; run the code, then spend the time on the two pictures and the table of approaches. In Topic 4, leave 5 minutes for learners to try their own photo.

---

## <font color='blue'>Scenario</font>

One second in the life of a robot cart in a Delhivery-style parcel warehouse:

| Moment | What happens | What the cart needs to know |
|:--|:--|:--|
| 0.0 s | The ceiling camera takes a picture of the aisle | Nothing yet: it is a grid of numbers |
| 0.2 s | Software reads the picture | **What** is in the aisle: a person, a parcel, a trolley? |
| 0.4 s | Software locates each object | **Where** is it: in my lane, or beside it? |
| 0.6 s | The cart chooses an action | STOP, GO ROUND or GO |
| 1.0 s | The next picture arrives | Everything again |

The cart drives from left to right, between two yellow lines. The team has 120 frames from the ceiling camera, each 64 × 96 pixels, and a list of every object in them.

> <font color="red">**🎯 Instructor Note**</font> The company and the timings are only the setting; the frames are drawn for teaching. Upload the five files in `data/` to Colab first: two `.npz`, one `.csv` and two `.jpg` (real photos, free to use).
> Outputs came from TensorFlow 2.17 with Keras 3.16 on CPU; a newer Colab version shows the same pattern, but decimals can differ.

---

## <font color='blue'>Problem Statement</font>

The first version of the cart used a classifier. For one frame it answered "person", so the cart stopped, and it kept stopping all morning for people standing safely in the next lane. An engineer told it to ignore people unless it was very sure. That afternoon it failed to stop for a worker who really was in its lane. The name alone was not enough, and neither was turning up the caution dial.

> <font color='purple'>**What must a camera system report, beyond a name, so that a cart stops for a person in its lane and keeps moving for everyone else?**</font>

> <font color="red">**🎯 Instructor Note**</font> Poll: "What was missing? A) a longer list of names, B) the place of each object, C) a sharper camera, D) a higher confidence cutoff." Give learners 30 seconds to respond in chat. Reveal the answer in the Closing.

---

## <font color='blue'>What We Will Use</font>

The CNN from the last session, plus one large model that someone else has already trained.

| Topic | Tools | In one line |
|:-:|:--|:--|
| 1 | `np.where` on a mask, Matplotlib `Rectangle` | Compare a name, a box and an outline for the same frame |
| 2 | a small `Conv2D` network, `windows`, `iou`, `detect` | Slide a classifier over the frame and keep the best boxes |
| 3 | an `action` function | Turn names and boxes into STOP, GO ROUND or GO |
| 4 | `MobileNetV2`, `preprocess_input`, `decode_predictions` | Name a new photo with no training at all |

---

## <font color='blue'>How: Walking Through the Warehouse Aisle</font>

```mermaid
flowchart LR
    A["Topic 1<br>Name, box, outline"] --> B["Topic 2<br>Build a detector"]
    B --> C["Topic 3<br>Boxes to actions"]
    C --> D["Topic 4<br>Reuse a trained model"]
    D --> E["Closing<br>Stop or go"]
    style A fill:#2563eb,stroke:#1e3a8a,color:#ffffff
    style B fill:#16a34a,stroke:#14532d,color:#ffffff
    style C fill:#b45309,stroke:#78350f,color:#ffffff
    style D fill:#7c3aed,stroke:#4c1d95,color:#ffffff
    style E fill:#dc2626,stroke:#7f1d1d,color:#ffffff
```

---

## <font color='blue'>Topic 1: One Frame, Three Questions</font> `25 min`

> <font color='purple'>**The cart was told "person" and still did the wrong thing. What else could a camera system tell it?**</font>

Last session your CNN gave each toll photo one name. That worked because each photo held one vehicle. An aisle can hold nothing, one object or several.

### <font color='green'>Example: A name, a box and an outline for frame F3001</font>

> <font color='purple'>**What does each kind of answer look like?**</font>

```python
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
data = np.load("aisle_frames.npz")
frames, masks, ids = data["frames"], data["masks"], data["ids"]
objects = pd.read_csv("aisle_objects.csv")
names = ["floor", "parcel", "trolley", "person"]
print(frames.shape, masks.shape, len(objects), "objects")
print(objects[objects.frame_id == "F3001"].to_string(index=False))
```

**Output**

```
(120, 64, 96, 3) (120, 64, 96) 183 objects
frame_id object  x1  y1  x2  y2
   F3001 person  20  25  28  39
   F3001 parcel  63   8  73  20
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 5** `frames` holds the pictures. `masks` holds one number per pixel: 0 floor, 1 parcel, 2 trolley, 3 person.
- **Line 6** One row per object. A **bounding box** is the rectangle around an object, given by its left, top, right and bottom edges: `x1, y1, x2, y2`.
- **Output** 120 frames hold 183 objects. F3001 holds a person and a parcel.

```python
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, t in zip(axes, ["Classification: person", "Detection: 2 names, 2 boxes", "Segmentation: a label per pixel"]):
    ax.imshow(frames[0]); ax.set_title(t); ax.axis("off")
for o in objects[objects.frame_id == "F3001"].itertuples():
    axes[1].add_patch(Rectangle((o.x1 - 0.5, o.y1 - 0.5), o.x2 - o.x1, o.y2 - o.y1, fill=False, edgecolor="red", linewidth=2))
    axes[1].text(o.x1, o.y1 - 2, o.object, color="red", fontsize=10)
axes[2].imshow(masks[0], cmap="viridis")
plt.tight_layout(); plt.show()
```

**Output**

<p align="center"><img src="images/01_three_answers.png" alt="The same aisle frame three times, seen from above, with two yellow lane lines, a person in a red shirt in the middle lane and a parcel above the lane. Left, titled Classification: person. Middle, red boxes with names around the person and the parcel. Right, a mask: dark floor, a yellow oval for the person, a blue rectangle for the parcel" width="900"></p>

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 2–3** The same frame three times, one per kind of answer.
- **Line 5** `Rectangle` needs the top-left corner, the width and the height. Subtracting 0.5 lines the box up with the pixel edges.
- **Line 7** The mask, with one colour per label.

| Task | Question | Answer for F3001 |
|:--|:--|:--|
| **Image classification** | What is this? | One name for the whole picture: "person". The parcel is lost. |
| **Object detection** | What is there, and where? | Two names, each with a box |
| **Segmentation** | Which pixels belong to what? | A label for every pixel, so the exact outline |

> <font color='green'>**Result**</font> Classification names the picture, detection locates each object, segmentation outlines it.

### <font color='green'>Extending it: How much of a box is really the object?</font>

> <font color='purple'>**If the outline is more exact, why would anyone use boxes?**</font>

**Predict before running: What will happen?** A parcel seen from above is a rectangle and a person is an oval. Whose box is fuller?

> <font color="red">**🎯 Instructor Note**</font> Expected: the parcel fills its box completely (100%), the person only about four fifths (79%). The corners of the person's box are empty floor.

```python
mask = masks[0]
for code in [1, 3]:
    rows, cols = np.where(mask == code)
    x1, y1, x2, y2 = cols.min(), rows.min(), cols.max() + 1, rows.max() + 1
    area = (x2 - x1) * (y2 - y1)
    print(f"{names[code]:7} box ({x1}, {y1}, {x2}, {y2})  box area {area}  object pixels {len(rows)}  share {len(rows) / area:.0%}")
print("numbers to store: 1 name |", 2 * 5, "for 2 boxes |", mask.size, "for the mask")
```

**Output**

```
parcel  box (63, 8, 73, 20)  box area 120  object pixels 120  share 100%
person  box (20, 25, 28, 39)  box area 112  object pixels 88  share 79%
numbers to store: 1 name | 10 for 2 boxes | 6144 for the mask
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 3** The rows and columns of every pixel with this label.
- **Line 4** The smallest and largest row and column give the box, so a mask can always be turned into a box. The reverse is not possible.
- **Line 7** A box needs 5 numbers (a name and 4 edges). A mask needs one per pixel: $64 \times 96 = 6{,}144$.

> <font color='green'>**Result**</font> Outlines are exact but heavy, and someone has to mark every pixel of every training picture. Boxes are cheap and good enough for "is it in my lane?". Outlines pay off when the shape matters, for example for a gripper that picks up a parcel.

### <font color='green'>Extending it: Two trolleys in one frame</font>

> <font color='purple'>**Frame F3004 has two trolleys. Which answers can count them?**</font>

```python
i = list(ids).index("F3004")
print("trolley pixels in the mask:", (masks[i] == 2).sum())
print(objects[objects.frame_id == "F3004"].to_string(index=False))
```

**Output**

```
trolley pixels in the mask: 284
frame_id  object  x1  y1  x2  y2
   F3004 trolley  16   8  30  20
   F3004 trolley  54  46  68  58
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** The mask says 284 pixels are "trolley". It does not say how many trolleys.
- **Line 3** The box list has one row per trolley, so counting is easy.

> <font color='green'>**Result**</font> This mask is **semantic segmentation**: one label per kind of thing. Giving each object its own separate mask is called **instance segmentation**, and that one can count.

### <font color='purple'>Quiz 1</font>

**Question:** A parking app must show how many cars are in a photo of a car park and mark each one on the screen. It does not need exact outlines. Which task fits best?

**Options:**
- A) Image classification
- B) Semantic segmentation
- C) Object detection
- D) Any of the three, since all of them find cars

**Correct Answer:** C

**Explanation:**
- **A)** Wrong: it gives one name for the whole photo, "car park" or "car", with no count and no place.
- **B)** Wrong: it marks car pixels but does not separate one car from the next, and it costs more than needed.
- **C)** Correct: one box per car gives both the count and the place.
- **D)** Wrong: only a list of separate objects gives a count directly.

---

## <font color='blue'>Topic 2: Common Approaches to Finding Objects</font> `35 min`

> <font color='purple'>**The boxes in Topic 1 were marked by people. How can a machine produce them for a frame it has never seen?**</font>

### <font color='green'>Example: Slide a small classifier over the frame</font>

> <font color='purple'>**Last session a filter slid over a photo. What if a whole classifier slides over the frame?**</font>

First, a CNN that names a small 16 × 16 patch: floor, parcel, trolley or person. The file `aisle_patches.npz` holds 1,143 such patches, cut from the first 90 frames only.

```python
import keras
from keras import layers
p = np.load("aisle_patches.npz")
X, y = p["patches"] / 255.0, np.array([names.index(l) for l in p["labels"]])
keras.utils.set_random_seed(42)
cnn = keras.Sequential([keras.Input(shape=(16, 16, 3)), layers.Conv2D(8, 3, activation="relu"), layers.MaxPooling2D(2),
    layers.Conv2D(16, 3, activation="relu"), layers.MaxPooling2D(2), layers.Flatten(), layers.Dense(4, activation="softmax")])
cnn.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h = cnn.fit(X, y, epochs=40, batch_size=32, verbose=0)
print(X.shape, np.bincount(y), "training accuracy:", round(h.history["accuracy"][-1], 3))
```

**Output**

```
(1143, 16, 16, 3) [720 144 159 120] training accuracy: 0.997
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 6–7** The same layers as the toll CNN, with a smaller input and 4 classes.
- **Output** 720 floor, 144 parcel, 159 trolley and 120 person patches. "Floor" is a class of its own, because most windows will contain nothing. Training accuracy is 0.997; the fair test comes later, on frames 91 to 120.

Now place a 16 × 16 window at the top-left corner, ask the CNN, move 4 pixels, and ask again, all over the frame.

**Predict before running: What will happen?** F3001 holds 2 objects. Will exactly 2 windows report an object?

> <font color="red">**🎯 Instructor Note**</font> Expected: more than 2. Neighbouring windows all see part of the same object, so 8 windows report one. Some even call the edge of the person a parcel.

```python
spots = [(x, y) for y in range(0, 49, 4) for x in range(0, 81, 4)]
def windows(frame, cutoff=0.5):
    crops = np.array([frame[y:y + 16, x:x + 16] for x, y in spots]) / 255.0
    probs = cnn.predict(crops, verbose=0)
    found = [(round(float(q[1:].max()), 3), names[q[1:].argmax() + 1], (x, y, x + 16, y + 16)) for q, (x, y) in zip(probs, spots)]
    return sorted([f for f in found if f[0] >= cutoff], reverse=True)
hits = windows(frames[0])
print(len(spots), "windows checked,", len(hits), "report an object")
for conf, name, box in hits: print(f"{conf:.3f} {name:7} {box}")
```

**Output**

```
273 windows checked, 8 report an object
1.000 person  (16, 24, 32, 40)
0.991 person  (16, 28, 32, 44)
0.981 parcel  (60, 8, 76, 24)
0.977 parcel  (60, 4, 76, 20)
0.952 person  (16, 20, 32, 36)
0.932 parcel  (20, 24, 36, 40)
0.699 parcel  (20, 20, 36, 36)
0.552 parcel  (12, 24, 28, 40)
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** 13 rows × 21 columns = 273 window positions.
- **Lines 3–4** Cut out all 273 patches and classify them in one go.
- **Line 5** For each window: the best score among the three object classes, its name and its box. `q[1:]` skips "floor".
- **Line 6** Keep windows whose score, called the **confidence**, reaches the cutoff; highest first.
- **Output** 8 windows for 2 objects. Three windows at the edge of the person say "parcel", one of them with 0.932.

> <font color='green'>**Result**</font> A classifier that slides becomes a detector, but it reports every object several times.

### <font color='green'>Extending it: Measure the overlap and keep the best box</font>

> <font color='purple'>**How does the computer know that two boxes are about the same object?**</font>

**Intersection over Union (IoU)** compares two boxes: the area they share, divided by the area they cover together. It is 1 for identical boxes and 0 for boxes that do not touch.

$$\boxed{\text{IoU} = \frac{\text{area shared by both boxes}}{\text{area covered by either box}}}$$

```python
def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    shared = max(w, 0) * max(h, 0)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return shared / (area(a) + area(b) - shared)
best = (16, 24, 32, 40)
print("same object, shifted window:", iou(best, (20, 24, 36, 40)))
print("the true person box:", round(iou(best, (20, 25, 28, 39)), 2))
print("the parcel window:", iou(best, (60, 8, 76, 24)))
```

**Output**

```
same object, shifted window: 0.6
the true person box: 0.44
the parcel window: 0.0
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 2–3** Width and height of the shared part. They are negative when the boxes do not touch.
- **Line 4** So we replace negatives with 0.
- **Line 8** By hand: shared $12 \times 16 = 192$; covered $256 + 256 - 192 = 320$; $\text{IoU} = 192 / 320 = 0.6$.
- **Line 9** The true box lies fully inside the window: $112 / 256 = 0.4375$. Our window has a fixed size, so it is always a loose fit.

Now use it: take the most confident box, drop every box that overlaps it, and repeat with the next one. This is called **non-maximum suppression**.

```python
def detect(frame, cutoff=0.5):
    kept = []
    for conf, name, box in windows(frame, cutoff):
        if all(iou(box, k[2]) < 0.2 for k in kept):
            kept.append((conf, name, box))
    return kept
for d in detect(frames[0]): print(d)
```

**Output**

```
(1.0, 'person', (16, 24, 32, 40))
(0.981, 'parcel', (60, 8, 76, 24))
```

```python
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
for ax, boxes, t in [(axes[0], hits, f"{len(hits)} overlapping windows"), (axes[1], detect(frames[0]), "After keeping the best box per object")]:
    ax.imshow(frames[0]); ax.set_title(t); ax.axis("off")
    for conf, name, (x1, y1, x2, y2) in boxes:
        ax.add_patch(Rectangle((x1 - 0.5, y1 - 0.5), 16, 16, fill=False, edgecolor="red", linewidth=2))
        if ax is axes[1]: ax.text(x1, y1 - 1.5, f"{name} {conf:.2f}", color="red", fontsize=11)
plt.tight_layout(); plt.show()
```

**Output**

<p align="center"><img src="images/02_windows_to_boxes.png" alt="Frame F3001 twice. Left: eight overlapping red windows, six around the person and two around the parcel. Right: one box around the person labelled person 1.00 and one around the parcel labelled parcel 0.98" width="900"></p>

#### <font color='#c2410c'>Code Explanation</font>

- **`detect`, line 3** `windows` returns the most confident boxes first, so the best box of each object is kept first.
- **`detect`, line 4** A box survives only if it overlaps every kept box by less than 0.2. The false "parcel" windows overlap the person's best window, so they go.

> <font color='green'>**Result**</font> Eight reports become two detections, each with a name, a confidence and a box.

### <font color='green'>Extending it: Does it work on frames it never saw?</font>

> <font color='purple'>**The patches came from frames 1 to 90. How does the detector do on frames 91 to 120?**</font>

```python
truth = {f: [(o.object, (o.x1, o.y1, o.x2, o.y2)) for o in objects[objects.frame_id == f].itertuples()] for f in ids}
total = reported = right = 0
for i in range(90, 120):
    found = detect(frames[i])
    total += len(truth[ids[i]]); reported += len(found)
    right += sum(any(n == name and iou(b, box) > 0.25 for _, n, b in found) for name, box in truth[ids[i]])
print("true objects:", total, "| boxes reported:", reported, "| objects found with the right name:", right)
```

**Output**

```
true objects: 42 | boxes reported: 42 | objects found with the right name: 42
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** The true names and boxes for each frame.
- **Line 6** An object counts as found when a box with the same name overlaps it with IoU above 0.25. Real projects usually ask for 0.5 or more; ours is lower because the window size is fixed.

> <font color='green'>**Result**</font> All 42 objects found, with no extra boxes. These drawings are clean and every object is about the same size, so expect lower numbers on real camera pictures.

### <font color='green'>Extending it: The approaches you will meet in real projects</font>

> <font color='purple'>**Our detector ran its CNN on 273 windows for one small frame. How do real systems avoid that?**</font>

> <font color="red">**🎯 Instructor Note**</font> Ask first: "Objects can be near or far, so we would need large and small windows too. What happens to 273?" Expected: it multiplies, and a large photo needs far more positions.

| Approach | How it works | Well-known examples | Fits when |
|:--|:--|:--|:--|
| **Sliding window** | Classify every window, keep the best boxes | What we just built | Learning the idea; objects of one size |
| **Two-stage detector** | Stage 1 proposes a few likely regions; stage 2 names them and adjusts the boxes | R-CNN, Faster R-CNN | Accuracy matters more than speed |
| **One-stage detector** | One pass over the picture predicts names and boxes together | YOLO, SSD | Live video |
| **Segmentation network** | Predicts a label for every pixel | U-Net (semantic), Mask R-CNN (instance) | The exact shape matters |

#### <font color='#c2410c'>Logic Explanation</font>

- All of them commonly use a CNN to find features first, as you did last session.
- Detectors in the first three rows typically end with the two ideas you coded: a confidence cutoff and non-maximum suppression. Some newer designs avoid the second.
- A **perception pipeline** is the whole chain: picture, features, names and boxes, clean-up, then a decision.

> <font color='green'>**Result**</font> For a moving cart, a one-stage detector is the usual first choice, because the answer must arrive before the cart does.

### <font color='purple'>Quiz 2</font>

**Question:** A detector returns three boxes: person 0.95 at (0, 0, 10, 10), person 0.80 at (0, 0, 10, 8), and person 0.90 at (50, 50, 60, 60). Boxes with IoU of 0.2 or more to a kept box are dropped. What is left?

**Options:**
- A) The 0.95 box and the 0.90 box
- B) Only the 0.95 box
- C) All three boxes
- D) The 0.95 box and the 0.80 box

**Correct Answer:** A

**Explanation:**
- **A)** Correct: the 0.80 box has IoU $80 / 100 = 0.8$ with the 0.95 box and is dropped; the 0.90 box shares nothing with it and stays.
- **B)** Wrong: the 0.90 box is far away, so it is a second person, not a repeat.
- **C)** Wrong: the first two boxes overlap by 0.8, so they describe the same person.
- **D)** Wrong: this keeps the repeat and loses the second person.

---

## <font color='blue'>Topic 3: From Boxes to What the Cart Does</font> `25 min`

> <font color='purple'>**We have names, confidences and boxes. How does a list like that become "STOP"?**</font>

In the autonomous vehicles masterclass you met the chain of sensing, perception, planning and control. Topic 2 built perception. Now we add one small planning rule.

### <font color='green'>Example: A rule that uses the name and the place</font>

> <font color='purple'>**When does an object matter to the cart?**</font>

The lane runs between the yellow lines, from row 21 to row 43. The cart enters from the left, so we look at objects that start in the first 48 columns.

**Predict before running: What will happen?** What should the cart do when the only object is a trolley that begins at column 48?

> <font color="red">**🎯 Instructor Note**</font> Expected: GO for this frame (F3005), because the trolley is not yet within the first 48 columns. The cart checks again on the next frame.

```python
LANE, AHEAD = (21, 44), 48
def action(found):
    in_way = [name for name, (x1, y1, x2, y2) in found if y1 < LANE[1] and y2 > LANE[0] and x1 < AHEAD]
    if "person" in in_way: return "STOP"
    return "GO ROUND" if in_way else "GO"
def drive(frame, cutoff=0.5):
    return action([(name, box) for conf, name, box in detect(frame, cutoff)])
for i in [0, 1, 4, 91]:
    print(ids[i], [(n, b) for _, n, b in detect(frames[i])], "->", drive(frames[i]))
```

**Output**

```
F3001 [('person', (16, 24, 32, 40)), ('parcel', (60, 8, 76, 24))] -> STOP
F3002 [] -> GO
F3005 [('trolley', (48, 36, 64, 52))] -> GO
F3092 [('trolley', (8, 24, 24, 40))] -> GO ROUND
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 3** An object is in the way if its box overlaps the lane rows and starts within the first 48 columns.
- **Line 4** A person in the way always means STOP.
- **Line 5** A parcel or trolley in the way means GO ROUND; otherwise GO.
- **Lines 6–7** `drive` is the full chain: frame, boxes, action.
- **Output** F3001 has a person in the lane: STOP. F3002 is empty: GO. F3092 has a trolley in the lane: GO ROUND.

```python
show = [list(ids).index(f) for f in ["F3001", "F3092", "F3096"]]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, i in zip(axes, show):
    ax.imshow(frames[i]); ax.set_title(f"{ids[i]}: {drive(frames[i])}"); ax.axis("off")
    ax.axvline(AHEAD - 0.5, color="white", linestyle="--")
    for conf, name, (x1, y1, x2, y2) in detect(frames[i]):
        ax.add_patch(Rectangle((x1 - 0.5, y1 - 0.5), 16, 16, fill=False, edgecolor="red", linewidth=2))
        ax.text(x1, y1 - 1.5, name, color="red", fontsize=10)
plt.tight_layout(); plt.show()
```

**Output**

<p align="center"><img src="images/03_three_actions.png" alt="Three aisle frames with detection boxes and a white dashed line at column 48. F3001, STOP: a person stands in the middle lane left of the line. F3092, GO ROUND: a trolley stands in the middle lane near the left edge. F3096, GO: two people and a trolley, all to the right of the dashed line" width="900"></p>

#### <font color='#c2410c'>Code Explanation</font>

- **Line 5** The dashed line marks column 48, the end of the zone the cart checks now.
- **Lines 6–8** Each detection with its box and name.

> <font color='green'>**Result**</font> F3096 shows two people, yet the cart may move: neither is in the zone it is about to enter. A classifier would only have said "person". The place makes the difference.

### <font color='green'>Extending it: How sure should the detector be?</font>

> <font color='purple'>**The engineer raised the cutoff so that the cart reacts only when "very sure". What happens?**</font>

> <font color="red">**🎯 Instructor Note**</font> Poll before running: "Which is worse for this cart, a false alarm or a missed person?" Expected: the missed person. A false alarm costs seconds.

```python
need = np.array([action(truth[f]) for f in ids[90:]])
for cutoff in [0.5, 0.9, 0.99]:
    got = np.array([drive(f, cutoff) for f in frames[90:]])
    missed = ((need == "STOP") & (got != "STOP")).sum()
    print(f"cutoff {cutoff}: right action {(got == need).sum()} of 30 | missed a STOP {missed} of {(need == 'STOP').sum()}")
```

**Output**

```
cutoff 0.5: right action 29 of 30 | missed a STOP 0 of 7
cutoff 0.9: right action 28 of 30 | missed a STOP 0 of 7
cutoff 0.99: right action 23 of 30 | missed a STOP 2 of 7
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** The correct action for each unseen frame, from the true boxes.
- **Line 4** The dangerous mistake: the cart should have stopped and did not.
- **Output** At 0.99 the cart fails to stop in 2 of 7 frames. One of them, F3099, has a person in the lane found with confidence 0.984: below the cutoff, so ignored.

> <font color='green'>**Result**</font> A higher cutoff does not make a system safer. It silences true detections. Choose the cutoff by asking which mistake costs more, as you did with precision and recall.

> <font color='#b45309'>**Common mistake**</font> Reading confidence as "chance of being right". It is a score from the network. Last session's CNN gave "car" 0.99 to a truck.

### <font color='purple'>Quiz 3</font>

**Question:** The detector reports a person with box (30, 2, 38, 16) and a parcel with box (10, 28, 22, 38). Using our rule (lane rows 21 to 43, first 48 columns), what does the cart do?

**Options:**
- A) STOP, because a person was detected
- B) GO, because the person is outside the lane
- C) STOP, because two objects were detected
- D) GO ROUND, because only the parcel is in the way

**Correct Answer:** D

**Explanation:**
- **A)** Wrong: the person's box ends at row 16, above the lane. This is the mistake of the first version of the cart.
- **B)** Wrong: the person is outside, but the parcel is in the lane and starts at column 10.
- **C)** Wrong: the rule looks at names and places, not at the number of objects.
- **D)** Correct: the parcel covers rows 28 to 37 and starts at column 10, and a parcel means GO ROUND.

---

## <font color='blue'>Topic 4: Reusing a Model Trained by Others</font> `25 min`

> <font color='purple'>**A forklift enters the aisle tomorrow. We have no forklift patches. Must we collect photos and train again?**</font>

### <font color='green'>Example: Ask MobileNetV2 about a real photo</font>

> <font color='purple'>**Can a model we never trained name a photo it has never seen?**</font>

**MobileNetV2** is a CNN made small enough for phones. Its published weights were learned from ImageNet: about 1.28 million labelled photos in 1,000 classes.

> <font color="red">**🎯 Instructor Note**</font> The first run downloads about 14 MB, so run it once before class. Ask for a guess: "Will 'forklift' be in the top 3?"

```python
from keras.applications import mobilenet_v2 as mb
net = mb.MobileNetV2(weights="imagenet")
def top3(path):
    photo = keras.utils.load_img(path, target_size=(224, 224))
    x = mb.preprocess_input(np.array(photo, dtype="float32")[None])
    return [(n, round(float(s), 3)) for _, n, s in mb.decode_predictions(net.predict(x, verbose=0), top=3)[0]]
print(f"{net.count_params():,} weights, output {net.output_shape}")
for guess in top3("forklift.jpg"): print(guess)
```

**Output**

```
3,538,984 weights, output (None, 1000)
('forklift', 0.957)
('tow_truck', 0.01)
('lumbermill', 0.004)
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** Downloads the network with its trained weights.
- **Line 4** Loads the photo at 224 × 224 pixels, the size this model expects.
- **Line 5** `preprocess_input` scales pixels to −1 to 1, the range used in its training. `[None]` adds the batch dimension.
- **Line 6** `decode_predictions` turns the 1,000 scores into names and keeps the top 3.
- **Output** "forklift" with 0.957. We wrote no training code: there is no `fit` anywhere.

> <font color='green'>**Result**</font> The model reuses what it learned from over a million photos. Using knowledge from one training job for a new purpose is the idea behind **transfer learning**.

### <font color='green'>Extending it: Photos outside its experience</font>

> <font color='purple'>**What does it say about a machine, or a camera view, that it was never taught?**</font>

```python
for guess in top3("wheel_loader.jpg"): print(guess)
plt.imsave("frame.png", frames[0])
print("our aisle frame:", top3("frame.png"))
every = [n for _, n, s in mb.decode_predictions(np.arange(1000.0)[None], top=1000)[0]]
print({w: w in every for w in ["forklift", "tractor", "wheel_loader", "person"]})
```

**Output**

```
('tractor', 0.468)
('forklift', 0.312)
('harvester', 0.071)
our aisle frame: [('leafhopper', 0.057), ('leaf_beetle', 0.047), ('iron', 0.045)]
{'forklift': True, 'tractor': True, 'wheel_loader': False, 'person': False}
```

<p align="center"><img src="images/04_borrowed_model.png" alt="Three pictures above three bar charts of MobileNetV2's top 3 scores. Forklift photo: forklift 0.957, the others near 0. Wheel loader photo: tractor 0.468, forklift 0.312, harvester 0.071. Aisle frame F3001: leafhopper 0.057, leaf beetle 0.047, iron 0.045" width="900"></p>

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** A photo of a wheel loader, a digging machine with a front bucket.
- **Lines 2–3** Our ceiling-camera frame, saved as a picture file.
- **Lines 4–5** A trick to list all 1,000 class names and look four of them up.
- **Output** "wheel_loader" is not on the list, so the model picks the nearest names it knows: tractor 0.468, forklift 0.312. For our frame its best guess is an insect, with a score of only 0.057. "person" is not one of its 1,000 names either.

> <font color='green'>**Result**</font> A borrowed model always answers with one of its own names. Scores spread thin, like 0.057, are a hint that the picture is unlike its training photos.

### <font color='green'>Extending it: Your own photo</font>

> <font color='purple'>**What does it see on your desk?**</font>

Upload a photo to Colab and call `top3("your_photo.jpg")`. Good choices: a cup, a keyboard, a backpack, a banana.

> <font color="red">**🎯 Instructor Note**</font> Give learners 5 minutes, then ask them to post the top guess and its score in chat. Ask who got a wrong name with a high score.

#### <font color='#c2410c'>Logic Explanation</font>

| | Our small CNN (Topic 2) | MobileNetV2 |
|:--|:--|:--|
| Trained by us? | Yes, on 1,143 patches | No |
| Knows | 4 classes, from our ceiling camera | 1,000 classes, from everyday photos |
| Gives | Names, and boxes once we slide it | One name list for the whole photo |
| Good for the cart? | Yes | Not as it is: no boxes, and no "person" class |

In practice, teams often keep the borrowed network's feature layers and train only a new last part on their own photos. That needs far fewer photos than starting from zero.

### <font color='purple'>Quiz 4</font>

**Question:** You show MobileNetV2 a photo of an auto-rickshaw part that is not among its 1,000 classes. What will it do?

**Options:**
- A) Return an error, because the class is unknown
- B) Return the closest names it knows, often with lower scores
- C) Learn the new part from your photo
- D) Return "unknown" with a score of 1.0

**Correct Answer:** B

**Explanation:**
- **A)** Wrong: any photo of the right size gives 1,000 scores; the model cannot tell that the class is missing.
- **B)** Correct: like the wheel loader, which became tractor 0.468 and forklift 0.312.
- **C)** Wrong: `predict` never changes the weights; only training does.
- **D)** Wrong: there is no "unknown" class in its list.

---

## <font color='blue'>Closing: Outcome & Summary</font> `10 min`

Back to the cart that stopped for everyone, and then failed to stop for one worker.

> <font color='purple'>**1. Which kind of answer does the cart need?**</font>

Detection: a name and a box for each object (Topic 1), produced by sliding a CNN and keeping the best boxes (Topic 2).

> <font color='purple'>**2. Does the full chain choose the right action on 30 unseen frames?**</font>

```python
got = np.array([drive(f) for f in frames[90:]])
print(pd.crosstab(need, got, rownames=["should"], colnames=["cart does"]))
for j in np.where(got != need)[0]:
    print(ids[90 + j], "true:", truth[ids[90 + j]], "| detected:", detect(frames[90 + j]))
```

**Output**

```
cart does  GO  GO ROUND  STOP
should
GO         17         1     0
GO ROUND    0         5     0
STOP        0         0     7
F3102 true: [('parcel', (34, 11, 44, 21))] | detected: [(0.992, 'parcel', (32, 8, 48, 24))]
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** Detector (Topic 2) and rule (Topic 3) together, with the 0.5 cutoff.
- **Line 2** The right action in 29 of 30 frames, and all 7 STOP frames caught.
- **Lines 3–4** The one mistake, F3102: the parcel's true box ends just above the lane, but our 16 × 16 window reaches 3 rows further, so the cart goes round for nothing. A loose box errs on the careful side here.

> <font color='purple'>**3. Could a borrowed model do the job alone?**</font>

No. MobileNetV2 names everyday photos well, but gives no boxes and has no "person" class (Topic 4).

### <font color='green'>Outcome</font>

| | Name only (first cart) | Names and boxes, cutoff 0.99 | Names and boxes, cutoff 0.5 |
|:--|:-:|:-:|:-:|
| Knows where the object is | No | Yes | Yes |
| STOP frames missed | Not tested: it stops for a person in any lane | 2 of 7 | 0 of 7 |
| Right action on 30 frames | Not tested | 23 | 29 |

> <font color='green'>**Therefore,**</font> a camera system must report what each object is **and** where it is, so the cart can stop for a person in its lane and keep moving for a person beside it. The cutoff must be chosen with the cost of a missed person in mind. The trade-off: a careful system makes a few needless moves, like F3102. These frames are clean drawings, so a real cart would need tests on real pictures and a second safety sensor before it drives near people.

> <font color="red">**🎯 Instructor Note**</font> Reveal the poll: B, the place of each object. D is what the engineer tried, and it made the cart less safe.

### <font color='green'>Summary</font>

| Learning objective | Takeaway |
|:--|:--|
| Classification, detection, segmentation | One name per picture; a name and a box per object; a label per pixel. |
| Common approaches | Sliding window, two-stage (Faster R-CNN), one-stage (YOLO, SSD), segmentation networks (U-Net, Mask R-CNN); IoU and non-maximum suppression remove repeated boxes. |
| From outputs to surroundings | Name + place + confidence feed a rule that chooses an action; the cutoff decides which mistakes you accept. |
| Load a pre-trained model | `MobileNetV2(weights="imagenet")`, resize to 224 × 224, `preprocess_input`, `predict`, `decode_predictions`. |
| Read predictions and scores | Forklift 0.957 was right; a low, spread-out list like 0.057 warns of an unfamiliar picture. |
| Transfer learning idea | The model learned from over a million photos, and you reused that knowledge with no training. |
| **Practical value** | You can tell which vision task a problem needs, and try a ready-made model before collecting a single training photo. |

---

# <font color='red'>Launch the Feedback Poll</font>

> <font color="red">**🎯 Instructor Note**</font> Reminder: launch the feedback poll now to collect learner feedback.
