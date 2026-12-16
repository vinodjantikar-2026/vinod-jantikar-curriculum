# <font color='#1d4ed8'>Lecture Script: Image Data and Computer Vision - How Machines See</font>

---

## <font color='blue'>Agenda</font>

The lecture runs as four topics. Each topic ends with a quiz.

| Topic | What we do | Learning objectives covered | Minutes |
|:-:|:--|:--|:-:|
| 1 | Open a photo as a grid of numbers | Understand how a digital image is stored as a grid of numbers (pixels) that a computer can process mathematically | 30 |
| 2 | Load and show the inspection photos | load and display sample images in Google Colab using Matplotlib | 20 |
| 3 | Find cracks, rust and wear in the numbers | understand what low-level features like edges, colours, and textures mean and why machines look for them when analysing images | 35 |
| 4 | Normalise the pixels and see why it matters | Normalise a set of images from the 0-255 pixel range to 0-1 using NumPy in Google Colab; display the original and normalised pixel value distributions side by side using Matplotlib; understand why this simple step makes neural network training faster and more stable - the model does not have to deal with large numbers that can cause gradient instability | 25 |
| — | Closing: Outcome & Summary | | 10 |
| | **Total** | | **120** |

> <font color="red">**🎯 Instructor Note**</font> Pace: Topic 3 carries the session; let learners guess each feature before the code prints it. Topic 2 is quick for anyone who has used `plt.subplots`, so keep it moving.

---

## <font color='blue'>Scenario</font>

An Indian Railways-style track inspection team, **by the numbers**:

- **1** camera fixed under an inspection trolley, pointing down at the concrete sleepers (the blocks that hold the rails)
- **64 × 64** pixels in each photo patch the camera saves
- **120** patches labelled by inspectors this month: **30** ok, **30** crack, **30** rust (orange stains from the rail clips), **30** worn (rough, pitted concrete)
- **4** sample patches also saved as JPG files for a quick look
- **0** patches the computer has "seen" the way an inspector does

The team wants the computer to flag cracked, rusted and worn sleepers so inspectors walk to those first.

> <font color="red">**🎯 Instructor Note**</font> The organisation is only the setting; `sleeper_patches.npz` (120 patches) and the 4 JPGs in `data/samples/` are invented for teaching. Upload both to Colab before class. Some patches are hard on purpose: 3 ok patches lie in shadow, 3 cracks are faint, 2 rust stains are small and 2 worn patches are only mildly rough. Outputs came from NumPy 1.26, Matplotlib 3.9 and TensorFlow 2.17 with Keras 3.16 on CPU.

---

## <font color='blue'>Problem Statement</font>

A contractor fed the 120 photos straight into a neural network. Its loss started near 97, then froze, and it answered "no rust" for every patch. The same week, a new inspector flagged patch P1002 as damaged because "it looks dark". It was a sound sleeper lying in the shadow of a bridge. Both mistakes came from not knowing what the computer actually receives when it gets a photo.

> <font color='purple'>**What does a computer actually see in a sleeper photo, which patterns in those numbers mark a crack, rust or wear, and how should the numbers be prepared before a network learns from them?**</font>

> <font color="red">**🎯 Instructor Note**</font> Poll: "Before a network learns from these photos, what should we do to the pixel values? A) nothing, numbers are numbers, B) divide them by 255, C) round them to whole numbers, D) turn them into text labels." Give learners 30 seconds to respond in chat. Reveal the answer in the Closing.

---

## <font color='blue'>What We Will Use</font>

NumPy arrays and Matplotlib from the data sessions, and one small Keras network from last week, in Google Colab.

| Topic | Tools | In one line |
|:-:|:--|:--|
| 1 | `np.load`, `.shape`, indexing `[row, col]`, `.mean(axis=2)` | Open the patches and read pixels as numbers |
| 2 | `plt.imread`, `plt.imshow`, `plt.subplots`, `cmap="gray"` | Load JPG files and show images and colour channels |
| 3 | `np.diff`, `np.abs`, a `features` function, `groupby` | Turn edges, colour and texture into one number each |
| 4 | `images / 255.0`, `plt.hist`, `keras.Sequential` with `Flatten` | Normalise pixels and compare training on raw and normalised inputs |

---

## <font color='blue'>How: Walking Through the Sleeper Photos</font>

```mermaid
flowchart LR
    A["Topic 1<br>A photo is a grid of numbers"] --> B["Topic 2<br>Load and display"]
    B --> C["Topic 3<br>Edges, colours, textures"]
    C --> D["Topic 4<br>Normalise 0-255 to 0-1"]
    D --> E["Closing<br>Which sleepers to inspect"]
    style A fill:#2563eb,stroke:#1e3a8a,color:#ffffff
    style B fill:#16a34a,stroke:#14532d,color:#ffffff
    style C fill:#b45309,stroke:#78350f,color:#ffffff
    style D fill:#7c3aed,stroke:#4c1d95,color:#ffffff
    style E fill:#dc2626,stroke:#7f1d1d,color:#ffffff
```

---

## <font color='blue'>Topic 1: A Photo Is a Grid of Numbers</font> `30 min`

> <font color='purple'>**An inspector sees a crack. What does the computer receive instead?**</font>

In the neural networks session you counted 150,528 input values for one colour phone photo: three per pixel. In the NumPy sessions you built 2D arrays, sliced rows and columns, and took means along an axis. A colour photo is exactly such an array, with one more dimension.

### <font color='green'>Example: Open the patches and read one pixel</font>

> <font color='purple'>**What shape and what kind of numbers does the camera hand us?**</font>

**Predict before running: What will happen?** What will `images.shape` be for 120 colour patches of 64 × 64 pixels?

> <font color="red">**🎯 Instructor Note**</font> Expected: (120, 64, 64, 3). Most learners forget the last 3, one number each for red, green and blue.

```python
import numpy as np
data = np.load("sleeper_patches.npz")
images, labels, ids = data["images"], data["labels"], data["ids"]
print(images.shape, images.dtype, images.min(), images.max())
print(list(zip(ids[:4].tolist(), labels[:4].tolist())))
```

**Output**

```
(120, 64, 64, 3) uint8 26 234
[('P1001', 'rust'), ('P1002', 'ok'), ('P1003', 'crack'), ('P1004', 'worn')]
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** An `.npz` file stores several NumPy arrays in one file.
- **Line 4** 120 patches × 64 rows × 64 columns × 3 colour values. Each value is a `uint8`: a whole number from 0 (none of that colour) to 255 (full). Here they run from 26 to 234.
- **Line 5** Each patch has an id and an inspector's label.

Each little square in a photo is a **pixel**. A colour pixel holds three numbers, its **channels**: how much red, green and blue light it has. A grey pixel has the three close together; an orange one has much more red than blue.

```python
crack = images[ids == "P1003"][0]
print(crack.shape, crack.size)
print("top-left pixel (R, G, B):", crack[0, 0])
gray = crack.mean(axis=2).round().astype(int)
print(gray[8:15, 0:6])
```

**Output**

```
(64, 64, 3) 12288
top-left pixel (R, G, B): [163 159 155]
[[178 176 174 168 166 162]
 [175 177 177 166 164 167]
 [ 88  87 107  85  79  93]
 [ 83 101  92  86  89  88]
 [180 172 169 170 165 169]
 [177 174 170 170 165 169]
 [171 178 166 169 171 168]]
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** Boolean indexing picks the patch whose id is P1003.
- **Line 2** One patch: $64 \times 64 \times 3 = 12{,}288$ numbers.
- **Line 3** Row 0, column 0: red 163, green 159, blue 155, a light grey.
- **Line 4** Averaging the 3 channels gives one brightness per pixel, a grey version of the photo.
- **Line 5** Rows 8 to 14, columns 0 to 5. Rows 10 and 11 drop to about 80 to 107: that dark band **is** the crack.

<p align="center"><img src="images/01_pixel_grid.png" alt="Left: patch P1003, a light grey concrete surface with a dark crack running across the top, with a small red box at the left edge around rows 8 to 14. Right: the red box enlarged into a 7 by 6 grid of brightness numbers; rows 8, 9 and 12 to 14 read about 162 to 180, while rows 10 and 11 read 79 to 107 and are drawn dark" width="900"></p>

> <font color='green'>**Result**</font> The computer never sees "a crack". It sees 12,288 numbers, and the crack is two rows of numbers about 80 lower than their neighbours.

### <font color='green'>Extending it: Change the photo with arithmetic</font>

> <font color='purple'>**If a photo is an array, can ordinary maths change the picture?**</font>

```python
darker = (crack * 0.5).astype(np.uint8)
flipped = crack[:, ::-1]
print(crack[11, 0], "->", darker[11, 0])
print(crack[0, 63], "==", flipped[0, 0])
print("average value:", crack.mean().round(1), "->", darker.mean().round(1))
```

**Output**

```
[87 84 78] -> [43 42 39]
[169 165 160] == [169 165 160]
average value: 166.2 -> 82.9
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** Multiplying every number by 0.5 makes the whole photo half as bright.
- **Line 2** Reading the columns backwards (`::-1`) mirrors the photo left to right.
- **Line 4** The pixel that was at the far right (column 63) is now at column 0.
- **Line 5** The average drops from 166.2 to 82.9, close to half; `uint8` cuts off the decimals.

> <font color='green'>**Result**</font> Brightening, darkening, flipping and cropping are just maths on the array. This is why a computer can process images at all.

### <font color='purple'>Quiz 1</font>

**Question:** A colour photo is 32 × 32 pixels. How many numbers does the computer store for it?

**Options:**
- A) 1,024
- B) 96
- C) 3,072
- D) 32,768

**Correct Answer:** C

**Explanation:**
- **A)** Wrong: $32 \times 32 = 1{,}024$ counts pixels, not the 3 channels in each.
- **B)** Wrong: $32 \times 3 = 96$ covers only one row.
- **C)** Correct: $32 \times 32 \times 3 = 3{,}072$, one red, green and blue value per pixel.
- **D)** Wrong: $32^3$ multiplies by 32 instead of by the 3 channels.

---

## <font color='blue'>Topic 2: Loading and Displaying Images</font> `20 min`

> <font color='purple'>**Numbers are hard to check by eye. How do we turn them back into pictures, and load a photo file in the first place?**</font>

### <font color='green'>Example: Load a JPG and show it</font>

> <font color='purple'>**What does `plt.imread` give us for a JPG file?**</font>

```python
import matplotlib.pyplot as plt
img = plt.imread("samples/sleeper_crack.jpg")
print(type(img).__name__, img.shape, img.dtype, img.min(), img.max())
plt.imshow(img)
plt.title("sleeper_crack.jpg"); plt.axis("off"); plt.show()
```

**Output**

```
ndarray (64, 64, 3) uint8 59 190
```

<p align="center"><img src="images/02_sleeper_crack_displayed.png" alt="The JPG sample sleeper_crack.jpg shown by imshow: light grey concrete with a thin dark crack running across the upper part of the patch" width="900"></p>

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** `plt.imread` reads the file into a NumPy array: the same (64, 64, 3) grid of 0 to 255 numbers.
- **Line 3** This JPG holds patch P1003. JPG files are compressed, so a few values differ slightly from the `.npz` copy.
- **Line 4** `plt.imshow` draws an array as a picture: each (R, G, B) triple becomes one coloured square.
- **Line 5** A title, and no axis ticks.

> <font color='green'>**Result**</font> `imread` turns a picture file into numbers; `imshow` turns numbers back into a picture.

### <font color='green'>Extending it: Show many patches at once</font>

> <font color='purple'>**How do we check eight labelled patches in one go?**</font>

```python
fig, axes = plt.subplots(2, 4, figsize=(10, 5.5))
for ax, i in zip(axes.ravel(), range(8)):
    ax.imshow(images[i])
    ax.set_title(f"{ids[i]}: {labels[i]}"); ax.axis("off")
plt.tight_layout(); plt.show()
```

**Output**

<p align="center"><img src="images/03_eight_patches.png" alt="A 2 by 4 grid of the first eight patches with titles: P1001 rust, an orange-brown round stain on grey concrete; P1002 ok, a plain but much darker grey patch; P1003 crack, a dark line across the top; P1004 worn, rough speckled concrete; P1005 ok and P1007 ok, plain light grey; P1006 crack, a dark zigzag line near the bottom; P1008 rust, an orange stain on the right" width="900"></p>

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** A 2 × 4 grid of charts, as in the visualisation session.
- **Line 2** `axes.ravel()` lays the grid out as one list of 8, so one loop fills it.
- **Line 4** Id and label as the title of each patch.

> <font color='green'>**Result**</font> Looking first catches surprises: P1002 is labelled ok but is far darker than the others. We will come back to it.

### <font color='green'>Extending it: Look at one colour channel at a time</font>

> <font color='purple'>**Rust is orange. How does it look in the red, green and blue numbers separately?**</font>

```python
rust = plt.imread("samples/sleeper_rust.jpg")
fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
for ax, ch, name in zip(axes, range(3), ["Red", "Green", "Blue"]):
    ax.imshow(rust[:, :, ch], cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"{name} channel"); ax.axis("off")
plt.show()
print("centre pixel (R, G, B):", rust[32, 32], "| corner pixel:", rust[2, 2])
```

**Output**

```
centre pixel (R, G, B): [148 101  73] | corner pixel: [151 148 143]
```

<p align="center"><img src="images/04_rgb_channels.png" alt="Three grey-scale images of the rust sample. In the red channel the stain is barely visible, almost the same light grey as the concrete. In the green channel the stain is a medium-dark disc. In the blue channel the stain is a clearly dark disc" width="900"></p>

#### <font color='#c2410c'>Code Explanation</font>

- **Line 4** `rust[:, :, ch]` keeps one channel: a 2D grid. `cmap="gray"` draws it from black (0) to white (255).
- **Line 7** The corner (plain concrete) has red, green and blue close together. The rust centre keeps its red (148) but loses blue (73).

> <font color='green'>**Result**</font> Rust hides in the red channel and shows up dark in the blue one. Separating channels is how a machine "sees" colour.

> <font color='#b45309'>**Common mistake**</font> Calling `plt.imshow` on a single channel without `cmap="gray"`. Matplotlib then uses its default purple-to-yellow colour map, and the picture looks false-coloured. A second trap: `plt.imread` returns 0 to 255 whole numbers for JPG files but 0 to 1 decimals for PNG files, so always print `dtype`, `min` and `max` first.

### <font color='purple'>Quiz 2</font>

**Question:** You run `plt.imshow(rust[:, :, 0])` and the concrete appears yellow-green with a purple tint. Why?

**Options:**
- A) A 2D array is drawn with Matplotlib's default colour map; add `cmap="gray"` to see brightness as grey
- B) The JPG file is damaged
- C) `imread` loaded the channels in the wrong order
- D) Pixel values must be normalised before they can be displayed

**Correct Answer:** A

**Explanation:**
- **A)** Correct: one channel has no colour of its own, so Matplotlib colours it with its default map.
- **B)** Wrong: the full colour image displays correctly from the same file.
- **C)** Wrong: index 0 is red; the colours come from the colour map, not the channel order.
- **D)** Wrong: `imshow` draws 0 to 255 whole numbers directly, as the first example showed.

---

## <font color='blue'>Topic 3: Edges, Colours and Textures</font> `35 min`

> <font color='purple'>**An inspector spots a crack in a second. Which patterns in the numbers could a machine use to do the same?**</font>

**Low-level features** are simple patterns in nearby pixel values, before any idea of "crack" or "sleeper": an **edge** (a sharp jump between neighbouring pixels), a **colour** (the balance between channels) and a **texture** (how much values jitter across an area). Machines look for them because they survive changes in light and position, and because larger shapes are built from them.

### <font color='green'>Example: Find edges as jumps between neighbours</font>

> <font color='purple'>**How big are the jumps in brightness across the crack?**</font>

The **edge map** takes, for each pixel, the bigger of two jumps: to its right-hand neighbour and to the pixel below.

$$\boxed{\text{edge}(r, c) = \max\big(\,|g_{r,c+1} - g_{r,c}|,\ |g_{r+1,c} - g_{r,c}|\,\big)}$$

Here $g$ is the grey brightness from Topic 1.

**Predict before running: What will happen?** Where in rows 9 to 13 will the jumps be large?

> <font color="red">**🎯 Instructor Note**</font> Expected: at the two borders of the crack (rows 9 and 11), not inside it (row 10). Many learners expect the dark rows themselves to light up.

```python
def edge_map(img):
    g = img.mean(axis=2)
    dx = np.abs(np.diff(g, axis=1))[:-1, :]
    dy = np.abs(np.diff(g, axis=0))[:, :-1]
    return np.maximum(dx, dy)
edges = edge_map(crack)
print(edges.shape, "strongest jump:", edges.max().round(1), "| pixels with jump > 40:", (edges > 40).sum())
print(edges[9:14, 0:6].round().astype(int))
```

**Output**

```
(63, 63) strongest jump: 105.0 | pixels with jump > 40: 157
[[87 90 70 81 84 74]
 [ 5 20 22  6 14 28]
 [97 71 77 83 76 80]
 [ 8  3  1  4  3  1]
 [ 6  4  3  5  6  5]]
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** Grey brightness, as in Topic 1.
- **Line 3** `np.diff(..., axis=1)` subtracts each pixel from its right-hand neighbour; `np.abs` keeps the size of the jump.
- **Line 4** The same, downwards. Trimming one row or column makes both grids 63 × 63, since the last pixel has no neighbour.
- **Line 5** The bigger jump wins.
- **Output** Row 9 (light to dark: about 87) and row 11 (dark to light: about 97) are large. Row 10, inside the crack, and rows 12 and 13, plain concrete, are small. 157 pixels jump by more than 40.

```python
names = ["ok", "crack", "rust", "worn"]
samples = {n: plt.imread(f"samples/sleeper_{n}.jpg") for n in names}
fig, axes = plt.subplots(2, 4, figsize=(10, 5.5))
for j, n in enumerate(names):
    axes[0, j].imshow(samples[n]); axes[0, j].set_title(n)
    axes[1, j].imshow(edge_map(samples[n]), cmap="gray", vmin=0, vmax=60); axes[1, j].set_title(f"{n}: edge map")
for ax in axes.ravel(): ax.axis("off")
plt.tight_layout(); plt.show()
```

**Output**

<p align="center"><img src="images/05_edge_maps.png" alt="Top row: the four JPG samples, ok, crack, rust and worn. Bottom row: their edge maps. The ok and rust edge maps are almost black. The crack edge map shows a bright double white line tracing both borders of the crack. The worn edge map is bright speckle everywhere" width="900"></p>

> <font color='green'>**Result**</font> An edge is a big jump between neighbours. A crack makes a line of strong edges; plain concrete and even a rust stain, whose colour fades in gently, make almost none.

### <font color='green'>Extending it: One number each for edges, colour and texture</font>

> <font color='purple'>**Can we sum up each patch with a few numbers an inspector would agree with?**</font>

```python
def features(img):
    e = edge_map(img)
    return {"strong_edges": int((e > 40).sum()),
            "red_minus_blue": int((img[..., 0].astype(int) - img[..., 2]).max()),
            "texture": round(float(e.mean()), 1),
            "brightness": round(float(img.mean()), 1)}
for n in names:
    print(f"{n:6}", features(samples[n]))
```

**Output**

```
ok     {'strong_edges': 0, 'red_minus_blue': 8, 'texture': 5.9, 'brightness': 155.7}
crack  {'strong_edges': 157, 'red_minus_blue': 8, 'texture': 9.1, 'brightness': 166.6}
rust   {'strong_edges': 0, 'red_minus_blue': 86, 'texture': 5.6, 'brightness': 141.7}
worn   {'strong_edges': 401, 'red_minus_blue': 8, 'texture': 22.9, 'brightness': 129.2}
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 3, edges** How many pixels jump by more than 40.
- **Line 4, colour** The largest gap between red and blue in any pixel. `astype(int)` first, because `uint8` cannot hold negative results.
- **Line 5, texture** The average jump over the whole patch: smooth concrete jitters a little, rough concrete a lot.
- **Line 6** Overall brightness, to test whether "dark" means anything.
- **Output** Each defect stands out on its own number: crack on strong edges (157), rust on red minus blue (86), worn on texture (22.9).

### <font color='green'>Extending it: Check all 120 patches</font>

> <font color='purple'>**Do these numbers hold across every labelled patch, hard cases included?**</font>

```python
import pandas as pd
feat = pd.DataFrame([features(im) for im in images])
feat["label"] = labels
print(feat.groupby("label").agg(["min", "max"]).to_string())
```

**Output**

```
      strong_edges      red_minus_blue     texture       brightness       
               min  max            min max     min   max        min    max
label                                                                     
crack          122  202              8  10     6.8   9.3      135.9  167.9
ok               0    0              6  10     5.2   5.5       84.4  169.0
rust             0    0             73  88     4.8   5.5      134.6  163.6
worn             0  393              7   9    11.1  23.1      123.0  155.2
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** The four features for each of the 120 `.npz` patches, one row each.
- **Line 4** `groupby` and `agg`, as in the data exploration session: the smallest and largest value per label.
- **Output** Rust is the only label with red minus blue above 10 (73 to 88). Worn is the only one with texture above 9.3 (11.1 to 23.1); two mildly worn patches have no strong edges at all, so texture, not edges, is what marks wear. Crack is the only other label with strong edges (122 to 202). Brightness overlaps across all four labels.

```python
print(feat[ids == "P1002"].to_string())
```

**Output**

```
   strong_edges  red_minus_blue  texture  brightness label
1             0               6      5.3        86.8    ok
```

> <font color='green'>**Result**</font> P1002 is dark (86.8, against about 155 for most ok patches) but has no edges, no rust colour and smooth texture: it is sound concrete in shadow. Edges, colour and texture describe the surface; brightness mostly describes the light.

> <font color='#b45309'>**Common mistake**</font> Treating "darker" as "damaged", like the new inspector. Light changes with the weather and the time of day; edges and texture do not.

### <font color='purple'>Quiz 3</font>

**Question:** A new patch has `strong_edges` 0, `red_minus_blue` 9, `texture` 15.2 and `brightness` 140. Based on the table of 120 patches, what is it most likely to be?

**Options:**
- A) Crack
- B) Ok
- C) Rust
- D) Worn

**Correct Answer:** D

**Explanation:**
- **A)** Wrong: every crack had at least 122 strong edges; this one has 0.
- **B)** Wrong: ok patches had texture 5.2 to 5.5; 15.2 is far rougher.
- **C)** Wrong: rust patches had red minus blue of 73 or more; 9 is ordinary grey.
- **D)** Correct: texture 15.2 sits inside the worn range (11.1 to 23.1), and mildly worn patches can have 0 strong edges.

---

## <font color='blue'>Topic 4: Normalising Pixels from 0-255 to 0-1</font> `25 min`

> <font color='purple'>**Hand-picked features worked here. A network must learn its own features from the raw pixels. In what form should those pixels go in?**</font>

### <font color='green'>Example: Divide by 255</font>

> <font color='purple'>**What happens to the values when we divide every pixel by 255?**</font>

$$\boxed{x_{\text{normalised}} = \frac{x}{255}}$$

```python
X_raw = images.astype("float32")
X = X_raw / 255.0
print("raw:        min", X_raw.min(), " max", X_raw.max(), " mean", X_raw.mean().round(1))
print("normalised: min", X.min().round(3), " max", X.max().round(3), " mean", X.mean().round(3))
print(X_raw[0, 32, 32], "->", X[0, 32, 32].round(3))
```

**Output**

```
raw:        min 26.0  max 234.0  mean 146.3
normalised: min 0.102  max 0.918  mean 0.574
[147. 100.  74.] -> [0.576 0.392 0.29 ]
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 1** Decimal numbers first; `uint8` cannot hold 0.576.
- **Line 2** One division normalises all $120 \times 12{,}288 = 1{,}474{,}560$ values at once.
- **Line 5** Rust pixel $(147, 100, 74)$ becomes $(147/255, 100/255, 74/255) = (0.576, 0.392, 0.290)$.

```python
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
ax1.hist(X_raw.ravel(), bins=50, color="tab:orange"); ax1.set_title("Before: raw pixel values (0 to 255)")
ax2.hist(X.ravel(), bins=50, color="tab:blue"); ax2.set_title("After: normalised (0 to 1)")
for ax in (ax1, ax2): ax.set_xlabel("Pixel value"); ax.set_ylabel("Count")
plt.tight_layout(); plt.show()
```

**Output**

<p align="center"><img src="images/06_normalised_histograms.png" alt="Two histograms side by side with identical shapes. Left, raw pixel values from 0 to 255: most values sit between about 120 and 170, with a small low tail from the shadowed and cracked patches. Right, normalised values from 0 to 1: the same shape, with most values between about 0.47 and 0.66" width="900"></p>

> <font color='green'>**Result**</font> The shape of the distribution is unchanged; only the scale moves, from 0–255 to 0–1. No information is lost. It is the photo version of scaling features with `StandardScaler` in the preprocessing session.

### <font color='green'>Extending it: Train the same network on raw and on normalised pixels</font>

> <font color='purple'>**Does the scale really matter to a network? Train one network twice, as a rust detector.**</font>

> <font color="red">**🎯 Instructor Note**</font> Ask first: "Will the raw run learn more slowly, or not at all?" Expected: its loss starts near 97 and then freezes; the normalised run keeps learning.

```python
import keras
y = (labels == "rust").astype(int)
def train(inputs):
    keras.utils.set_random_seed(42)
    m = keras.Sequential([keras.Input(shape=(64, 64, 3)), keras.layers.Flatten(),
                          keras.layers.Dense(16, activation="relu"), keras.layers.Dense(1, activation="sigmoid")])
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0003), loss="binary_crossentropy", metrics=["accuracy"])
    return m.fit(inputs, y, epochs=100, batch_size=16, validation_split=0.25, verbose=0).history
h_raw, h_norm = train(X_raw), train(X)
print("rust patches:", y.sum(), "| validation patches:", 30, "| no-rust share among them:", round(1 - y[90:].mean(), 2))
```

**Output**

```
rust patches: 30 | validation patches: 30 | no-rust share among them: 0.7
```

#### <font color='#c2410c'>Code Explanation</font>

- **Line 2** Target: 1 for rust, 0 for anything else.
- **Line 5** `Flatten` lays the 64 × 64 × 3 grid out as one row of 12,288 inputs for the `Dense` layer.
- **Line 7** Adam with a learning rate of 0.0003, smaller than its 0.001 default; both runs use the same one.
- **Line 9** The same seed, network and settings; only the inputs differ.
- **Line 10** The last 30 patches are for validation; 21 of them (0.70) are not rust.

```python
for e in [1, 2, 3, 10, 50, 100]:
    print(f"epoch {e:>3}: raw loss {h_raw['loss'][e-1]:>6.2f}  val acc {h_raw['val_accuracy'][e-1]:.2f}  |  normalised loss {h_norm['loss'][e-1]:.2f}  val acc {h_norm['val_accuracy'][e-1]:.2f}")
```

**Output**

```
epoch   1: raw loss  96.90  val acc 0.67  |  normalised loss 0.69  val acc 0.70
epoch   2: raw loss   0.70  val acc 0.70  |  normalised loss 0.61  val acc 0.70
epoch   3: raw loss   0.69  val acc 0.70  |  normalised loss 0.56  val acc 0.70
epoch  10: raw loss   0.69  val acc 0.70  |  normalised loss 0.53  val acc 0.70
epoch  50: raw loss   0.67  val acc 0.70  |  normalised loss 0.41  val acc 0.70
epoch 100: raw loss   0.66  val acc 0.70  |  normalised loss 0.32  val acc 0.77
```

```python
plt.figure(figsize=(10, 4))
plt.plot(range(1, 101), h_raw["loss"], label="raw 0-255 inputs")
plt.plot(range(1, 101), h_norm["loss"], label="normalised 0-1 inputs")
plt.yscale("log"); plt.xlabel("Epoch"); plt.ylabel("Training loss (log scale)")
plt.title("Same network, same seed: rust or no rust"); plt.legend(); plt.grid(alpha=0.3); plt.show()
```

**Output**

<p align="center"><img src="images/07_raw_vs_normalised_loss.png" alt="Training loss over 100 epochs on a log scale. The raw-input line starts at about 97, drops to about 0.70 by epoch 2 and then stays flat, ending at 0.66. The normalised-input line starts at 0.69 and falls steadily to 0.32 at epoch 100" width="900"></p>

#### <font color='#c2410c'>Logic Explanation</font>

- **Raw inputs:** each hidden neuron adds up 12,288 values as large as 234. The first scores are huge, so the sigmoid says 0 or 1 with full confidence, and is often confidently wrong: loss 96.90. The corrections that follow are just as huge. After them, all 16 hidden neurons output 0 for every patch, so the network gives the same answer for every photo. "No rust" for all 30 validation patches is right 0.70 of the time, and it never moves from there.
- **Normalised inputs:** values between 0.10 and 0.92 give sensible first scores. Loss starts at 0.69, a coin toss for two classes, and falls steadily to 0.32. Validation accuracy rises above the 0.70 "always no rust" level to 0.77.

Small, similar-sized inputs keep the weighted sums and the gradient-descent corrections small, so each update is a step, not a jump. That is the training-basics lesson about learning rates, seen from the input side.

> <font color='green'>**Result**</font> On raw pixels the network was knocked out in two epochs; on normalised pixels it learned. Divide by 255 before training on any image.

> <font color='#b45309'>**Common mistake**</font> Normalising twice. PNG files from `plt.imread` already come as 0 to 1; dividing them by 255 again squeezes every pixel into 0 to 0.004.

### <font color='purple'>Quiz 4</font>

**Question:** A pixel's green value is 204. What is it after normalising, and why do we bother?

**Options:**
- A) 204: normalising only changes the picture's colours, not the numbers
- B) 0.8: $204 / 255$, so every input sits between 0 and 1 and training corrections stay small
- C) 0.204: divide by 1,000 to make it smaller
- D) 0.5: every pixel is moved to the middle of the range

**Correct Answer:** B

**Explanation:**
- **A)** Wrong: normalising changes the numbers and leaves the picture's look unchanged.
- **B)** Correct: $204/255 = 0.8$; small, same-scale inputs kept training stable in the rust test.
- **C)** Wrong: the brightest pixel (255) would become 0.255, so the range would not be 0 to 1.
- **D)** Wrong: that would erase every difference between pixels, and with it every edge.

---

## <font color='blue'>Closing: Outcome & Summary</font> `10 min`

Back to the contractor's frozen network and the inspector's "dark" sleeper.

> <font color='purple'>**1. What does the computer see?**</font>

A grid of 64 × 64 pixels with 3 channels: 12,288 numbers from 0 to 255 (Topic 1). We can draw them back as a picture to check our work (Topic 2).

> <font color='purple'>**2. Which patterns mark a defect?**</font>

Edges for cracks, red minus blue for rust, texture for wear; brightness only tells us about the light (Topic 3). A simple rule using the three features, with thresholds read from the Topic 3 table:

```python
def rule(f):
    if f["red_minus_blue"] > 40: return "rust"
    if f["texture"] > 10: return "worn"
    if f["strong_edges"] > 50: return "crack"
    return "ok"
guess = feat.apply(rule, axis=1)
print("rule right on", (guess == feat["label"]).sum(), "of", len(feat))
print(pd.crosstab(feat["label"], guess.rename("rule says")).to_string())
```

**Output**

```
rule right on 120 of 120
rule says  crack  ok  rust  worn
label                           
crack         30   0     0     0
ok             0  30     0     0
rust           0   0    30     0
worn           0   0     0    30
```

#### <font color='#c2410c'>Code Explanation</font>

- **Lines 2–4** Colour first, then texture, then edges, because worn patches can also have strong edges.
- **Line 6** `apply(..., axis=1)` runs the rule on each patch's row of features.
- **Line 8** `pd.crosstab` counts label against rule: every patch lands on the diagonal, including P1002 in the shadow and the faint cracks.

> <font color='purple'>**3. How should the pixels go into a network?**</font>

Divided by 255, so they sit between 0 and 1 (Topic 4).

### <font color='green'>Outcome</font>

| Question | Answer from the numbers |
|:--|:--|
| What one patch is to the computer | $64 \times 64 \times 3 = 12{,}288$ whole numbers from 0 to 255 |
| Crack | 122 to 202 strong edges (ok patches: 0) |
| Rust | Red minus blue 73 to 88 (all others: 10 or less) |
| Wear | Texture 11.1 to 23.1 (all others: 9.3 or less) |
| P1002, "it looks dark" | Brightness 86.8, but 0 edges, no rust colour, smooth: ok |
| Network on raw pixels | Loss 96.90 at epoch 1, then stuck; says "no rust" for all (0.70) |
| Network on normalised pixels | Loss 0.69 to 0.32; validation accuracy 0.77 |

> <font color='green'>**Therefore,**</font> the computer sees a sleeper as 12,288 numbers, and cracks, rust and wear are patterns in those numbers: jumps between neighbours, a gap between red and blue, and jitter across the surface. Darkness is not one of them, so P1002 needs no visit. Before any network learns from the photos, the pixels must be divided by 255; the contractor's network froze because it was fed raw 0 to 255 values. The trade-off: the hand-made rule was tuned on these same 120 patches, so it must be checked on next month's photos before inspectors rely on it.

> <font color="red">**🎯 Instructor Note**</font> Reveal the poll: B, divide by 255. A is the contractor's mistake; C and D throw information away or change nothing useful.

### <font color='green'>Summary</font>

| Learning objective | Takeaway |
|:--|:--|
| Images as grids of numbers | A colour image is a (height, width, 3) array of 0 to 255 values; every edit, from darkening to flipping, is maths on that array. |
| Load and display images | `plt.imread` turns a file into an array; `plt.imshow` turns it back; check `dtype`, `min` and `max`, and use `cmap="gray"` for one channel. |
| Edges, colours and textures | Edges are jumps between neighbours, colour is the balance of channels, texture is local jitter; they mark the surface and ignore the lighting. |
| Normalise 0-255 to 0-1 | `images / 255.0` keeps the distribution's shape but shrinks the scale; with it the network learned, without it the network froze. |
| **Practical value** | Before training on any photos, you can open them as numbers, look at them, measure simple features and scale them the way a network needs. |

---

# <font color='red'>Launch the Feedback Poll</font>

> <font color="red">**🎯 Instructor Note**</font> Reminder: launch the feedback poll now to collect learner feedback.
