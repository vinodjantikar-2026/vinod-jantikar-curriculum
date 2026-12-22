## <span style="color:#2F7DDE">Introduction to Convolutional Neural Networks (CNNs)</span>

### <span style="color:#2F7DDE">Mental Map</span>

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 45, 'rankSpacing': 55, 'padding': 20}}}%%
flowchart TB
  CUR["<b>Current Session</b><br/>Introduction to Convolutional Neural Networks (CNNs)"]
  Q["<b>The Big Question</b><br/><i>How can a computer spot a pattern no matter where it sits in a photo?</i>"]
  CV["<b>Course use case</b><br/>Train a network on 105 toll-plaza photos to tell a bus, a car and a truck apart"]
  RL["<b>Real-world example</b><br/>A Diwali rangoli contest where you name each design through a small hole cut in a card"]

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

Have you ever wondered how you recognise a lotus rangoli, even when it is drawn in a corner?

By the end of this session, you will be able to:

- <span style="color:#D9660B">**Explain**</span> why one small card hole can find a petal anywhere on the floor.
- <span style="color:#D9660B">**Describe**</span> what each card picks out, such as a line, a curve or a patch of red.
- <span style="color:#D9660B">**Trace**</span> how lines become petals, and petals become a lotus.
- <span style="color:#D9660B">**Judge**</span> a design-namer by testing it on 4 photos it has never seen.
- <span style="color:#D9660B">**Build**</span> a small network that names a design from one photo.

> <span style="color:#2F7DDE">**Topics you will meet:**</span> convolutional neural networks, filters, building a CNN in Keras, training and test accuracy, feature maps, and deeper layers.
>
> Join the session to learn each of these in detail.

---

### <span style="color:#2F7DDE">Why You Are Learning This Topic</span>

Your colony holds a rangoli contest for Diwali. A friend hands you a card with a small square hole. You must name each design by looking only through that hole. So you slide the card across the floor, row by row. You spot a curve here, a dot there, and soon you say "lotus!"

A <span style="color:#D9660B">**filter**</span> means a small window that slides over a photo and looks for one pattern.

In your course, you will build a network that learns its own filters from photos.

> <span style="color:#2F7DDE">**Think about it:**</span> If the lotus moves one metre to the left, do you need a new card?

---

### <span style="color:#2F7DDE">The Rangoli Card Puzzle</span>

You slide 3 cards over 3 designs and count how often each card finds its pattern.

| Design | Curve card | Straight-line card | Dot card |
|:------:|:----------:|:------------------:|:--------:|
| Lotus | 16 | 0 | 1 |
| Star | 0 | 12 | 1 |
| Peacock | 9 | 2 | 14 |

<span style="color:#D9660B">**What you want to happen:**</span>

- Each card finds its pattern in any corner of the floor.
- The counts are enough to name the design.
- The same cards work on a rangoli you have never seen.

Here is how it might start. You do not need to understand it yet.

```python
floor, card = [0, 0, 1, 1, 0, 0], [-1, 1]
found = [floor[i] * card[0] + floor[i + 1] * card[1] for i in range(5)]
print(found)
```

> <span style="color:#D9660B">**Wonder about this:**</span>
>
> - Who decides which patterns the cards should look for?
> - How would you go from "16 curves" to the word "lotus"?

---

### <span style="color:#2F7DDE">Think It Through</span>

There is no wrong first try. Keep your guesses for the session.

**1. A new design gives 1 curve, 11 straight lines and 1 dot. Which design is it?**
Hint: Find the row of the table with the closest counts.

**2. You could memorise the colour of every floor tile instead. What goes wrong when the design moves?**
Hint: Think about which tiles would change.

**3. You practise on 12 photos and name all 12. Why should you also try 4 new ones?**
Hint: Remembering a photo is not the same as recognising a design.

---

### <span style="color:#2F7DDE">One Question to Carry Into the Session</span>

> <span style="color:#2F7DDE">**How can a network learn which small patterns to look for, without being told?**</span>
>
> And could you look inside it to see what it found?
