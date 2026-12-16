## <span style="color:#2F7DDE">Image Data and Computer Vision - How Machines See</span>

### <span style="color:#2F7DDE">Mental Map</span>

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 45, 'rankSpacing': 55, 'padding': 20}}}%%
flowchart TB
  CUR["<b>Current Session</b><br/>Image Data and Computer Vision - How Machines See"]
  Q["<b>The Big Question</b><br/><i>How does a computer see a photo when it only stores numbers?</i>"]
  CV["<b>Course use case</b><br/>Turn 120 railway-sleeper photos into grids of numbers and find the cracks, rust and wear"]
  RL["<b>Real-world example</b><br/>A phone photo of mangoes at a fruit stall, zoomed in until you see tiny coloured squares"]

  CUR ==> Q
  Q ==>|&nbsp;Used in the course&nbsp;| CV
  Q ==>|&nbsp;Seen in real life&nbsp;| RL

  classDef currSes fill:#ffe0b2,stroke:#ef6c00,color:#4e342e,stroke-width:3px
  classDef ask fill:#e3f2fd,stroke:#1565c0,color:#0d47a1,stroke-width:3px
  classDef val fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20

  class CUR currSes
  class Q ask
  class CV,RL val

  linkStyle default stroke-width:3px
```

---

### <span style="color:#2F7DDE">What You'll Learn</span>

Have you ever wondered what your phone stores when you photograph a mango?

By the end of this session, you will be able to:

- <span style="color:#D9660B">**Recall**</span> the 3 numbers each tiny square holds: red, green and blue.
- <span style="color:#D9660B">**Describe**</span> how a 4 by 4 photo becomes 16 squares and 48 numbers.
- <span style="color:#D9660B">**Demonstrate**</span> how a grid of numbers turns back into a picture on screen.
- <span style="color:#D9660B">**Calculate**</span> 204 out of 255 as a number between 0 and 1.
- <span style="color:#D9660B">**Differentiate**</span> a ripe mango from a raw one using only its colour numbers.
- <span style="color:#D9660B">**Check**</span> where the plate ends by finding the biggest jump in the blue numbers.

> <span style="color:#2F7DDE">**Topics you will meet:**</span> pixels, colour channels, loading and displaying images, edges, colours and textures, and normalisation.
>
> Join the session to learn each of these in detail.

---

### <span style="color:#2F7DDE">Why You Are Learning This Topic</span>

You photograph mangoes at a fruit stall to send home. You pinch to zoom, again and again. Soon the mango turns into tiny coloured squares. Your phone stores each square as numbers, not as a mango. Yet an app can still tell a ripe mango from a raw one.

A <span style="color:#D9660B">**pixel**</span> means one tiny square of colour in a digital photo.

In your course, you will open photos as grids of numbers and find patterns a machine looks for.

> <span style="color:#2F7DDE">**Think about it:**</span> What changes in the numbers when the white plate ends and the mango begins?

---

### <span style="color:#2F7DDE">The Mango Photo Puzzle</span>

Here are 5 squares in a row, from the white plate into the mango.

| Square | Red | Green | Blue | What you see |
|:------:|:---:|:-----:|:----:|:------------:|
| 1 | 250 | 250 | 250 | White plate |
| 2 | 248 | 246 | 240 | White plate |
| 3 | 245 | 190 | 40 | Yellow skin |
| 4 | 240 | 185 | 35 | Yellow skin |
| 5 | 120 | 90 | 30 | Brown spot |

<span style="color:#D9660B">**What you want to happen:**</span>

- The app finds where the plate ends and the mango begins.
- It tells yellow skin from a brown spot using the numbers alone.
- Every number sits on the same small scale before the app learns from it.

Here is how it might start. You do not need to understand it yet.

```python
blue = [250, 240, 40, 35, 30]
print([blue[i + 1] - blue[i] for i in range(4)])
print([round(v / 255, 2) for v in blue])
```

> <span style="color:#D9660B">**Wonder about this:**</span>
>
> - How large is the count of numbers in one phone photo?
> - How would an app spot a brown spot without seeing it the way you do?

---

### <span style="color:#2F7DDE">Think It Through</span>

There is no wrong first try. Keep your guesses for the session.

**1. A square reads Red 245, Green 190, Blue 40. What colour do you picture?**
Hint: Look at which number is the biggest and which is the smallest.

**2. Where is the edge of the mango in the table?**
Hint: Follow the blue column and find the biggest jump between neighbours.

**3. Why might a computer prefer 0.75 to 190?**
Hint: Think about adding up thousands of large numbers.

---

### <span style="color:#2F7DDE">One Question to Carry Into the Session</span>

> <span style="color:#2F7DDE">**How does a computer see a photo when all it has is numbers?**</span>
>
> And which patterns in those numbers tell it where one thing ends and the next begins?
