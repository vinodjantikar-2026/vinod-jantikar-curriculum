## <span style="color:#2F7DDE">What Are Neural Networks? Intuition and Structure</span>

### <span style="color:#2F7DDE">Mental Map</span>

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 45, 'rankSpacing': 55, 'padding': 20}}}%%
flowchart TB
  CUR["<b>Current Session</b><br/>What Are Neural Networks? Intuition and Structure"]
  Q["<b>The Big Question</b><br/><i>How can rows of tiny checkers, each looking at one clue, recognise a whole photo?</i>"]
  CV["<b>Course use case</b><br/>Read a 3-row diagram that decides if each of 120 delivery photos is clear enough to use"]
  RL["<b>Real-world example</b><br/>A phone gallery that puts your food photos into a Food album on its own"]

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

Have you ever wondered how your phone puts food photos into a "Food" album without asking you?

By the end of this session, you will be able to:

- <span style="color:#D9660B">**Identify**</span> the row that reads, the middle row and the row that decides in a picture of 3 rows.
- <span style="color:#D9660B">**Explain**</span> how one checker, like a brain cell, adds up clues and stays silent below zero.
- <span style="color:#D9660B">**Calculate**</span> what 3 different speak-up rules turn the numbers −3, 0 and 2 into.
- <span style="color:#D9660B">**Examine**</span> how the same checkers could also sort selfies and screenshots into their own albums.
- <span style="color:#D9660B">**Judge**</span> which of the 3 speak-up rules suits the middle row best, and why.

> <span style="color:#2F7DDE">**Topics you will meet:**</span> neurons, input, hidden and output layers, ReLU, sigmoid and tanh, photo recognition, next-word prediction.
>
> Join the session to learn each of these in detail.

---

### <span style="color:#2F7DDE">Why You Are Learning This Topic</span>

You take 40 photos at a family dinner. The next morning, your gallery shows a new "Food" album. It holds 12 photos of plates and not one selfie. Nobody tagged a single photo. Your phone found the food by itself.

A <span style="color:#D9660B">**neural network**</span> means rows of small linked checkers, each adding up clues and passing a signal on.

In your course, you will read one of these networks part by part and see why each part is there.

> <span style="color:#2F7DDE">**Think about it:**</span> What clues would you look for to spot a food photo?

---

### <span style="color:#2F7DDE">The Food Album Puzzle</span>

Here are 5 photos and what 3 simple checkers scored them, out of 10.

| Photo | Warm colours | Round plate shape | Faces | Album the phone chose |
|:-----:|:------------:|:-----------------:|:-----:|:---------------------:|
| Biryani plate | 9 | 8 | 0 | Food |
| Family selfie | 6 | 1 | 9 | People |
| Sunset at the beach | 9 | 2 | 0 | Not food |
| Pizza on a tray | 8 | 6 | 0 | Food |
| Payment screenshot | 1 | 0 | 0 | Screenshots |

<span style="color:#D9660B">**What you want to happen:**</span>

- Every food photo lands in the Food album, even in dim light.
- Sunsets and orange walls stay out of it.
- The phone sorts 500 photos in seconds, with no tagging from you.

Here is how it might start. You do not need to understand it yet.

```python
import numpy as np
totals = np.array([-3.0, 0.0, 2.0])
print(np.maximum(0, totals))
```

> <span style="color:#D9660B">**Wonder about this:**</span>
>
> - Why not use one big checker that looks at everything at once?
> - Who decides how much each clue counts?

---

### <span style="color:#2F7DDE">Think It Through</span>

There is no wrong first try. Keep your guesses for the session.

**1. The sunset scores 9 for warm colours, the same as the biryani. How does the phone know it is not food?**
Hint: Look at what the other 2 checkers said about each photo.

**2. A checker's total comes out at −3. Should it pass on a small "no", or stay silent?**
Hint: Think of a friend who only speaks up when sure.

**3. The phone must now choose between 3 albums, not 2. What must change in the row that decides?**
Hint: Count the answers that row has to give.

---

### <span style="color:#2F7DDE">One Question to Carry Into the Session</span>

> <span style="color:#2F7DDE">**How do rows of tiny checkers, each looking at one clue, recognise a whole photo?**</span>
>
> And what goes wrong if every checker passes on every number it gets?
