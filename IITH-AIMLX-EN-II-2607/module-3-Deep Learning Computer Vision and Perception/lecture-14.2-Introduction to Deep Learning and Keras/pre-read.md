## <span style="color:#2F7DDE">Introduction to Deep Learning and Keras</span>

### <span style="color:#2F7DDE">Mental Map</span>

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 45, 'rankSpacing': 55, 'padding': 20}}}%%
flowchart TB
  CUR["<b>Current Session</b><br/>Introduction to Deep Learning and Keras"]
  Q["<b>The Big Question</b><br/><i>Why do stacked rows of checkers spot patterns that one formula misses?</i>"]
  CV["<b>Course use case</b><br/>Build a network that flags which of 150 car charging sessions will overheat"]
  RL["<b>Real-world example</b><br/>A plant app that names a plant from one photo of its leaf"]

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

Have you ever wondered how a plant app names a plant from one photo of a leaf?

By the end of this session, you will be able to:

- <span style="color:#D9660B">**Identify**</span> what each row in a stack could spot in a leaf photo, from edges to whole leaves.
- <span style="color:#D9660B">**Explain**</span> why one weighted score cannot say "only when both clues appear".
- <span style="color:#D9660B">**Calculate**</span> the count of numbers a stack of 3 middle rows must learn.
- <span style="color:#D9660B">**Trace**</span> how a model's score on its practice examples rises, round after round.
- <span style="color:#D9660B">**Compare**</span> a model with 1 middle row against one with 3 middle rows.
- <span style="color:#D9660B">**Judge**</span> when a bigger model starts to memorise instead of learn.

> <span style="color:#2F7DDE">**Topics you will meet:**</span> deep vs shallow models, hidden layers, Keras Sequential and Dense, compile, fit, accuracy per epoch, overfitting.
>
> Join the session to learn each of these in detail.

---

### <span style="color:#2F7DDE">Why You Are Learning This Topic</span>

On a walk, you photograph one leaf of a plant. The app answers: "Tulsi, 96% sure." It has never seen this plant before. It still knew.

<span style="color:#D9660B">**Deep learning**</span> means a network with a stack of middle rows, each building new clues from the row before.

In your course, you will build one of these networks in code and decide how deep it should be.

> <span style="color:#2F7DDE">**Think about it:**</span> What would you look at first to tell two green leaves apart?

---

### <span style="color:#2F7DDE">The Leaf Photo Puzzle</span>

A one-rule app added up 3 clues to name 5 leaves.

| Leaf photo | Jagged edge | Heart shape | Purple tint | One-rule app said | Right answer |
|:----------:|:-----------:|:-----------:|:-----------:|:-----------------:|:------------:|
| Tulsi | Yes | No | Yes | Tulsi | Tulsi |
| Mint | Yes | No | No | Tulsi | Mint |
| Betel | No | Yes | No | Betel | Betel |
| Peepal | No | Yes | No | Betel | Peepal |
| Red cabbage | No | No | Yes | Tulsi | Red cabbage |

<span style="color:#D9660B">**What you want to happen:**</span>

- The app names a plant from one photo, in sun or shade.
- Two leaves that look alike still get their own names.
- It works on new leaves, not only on its practice photos.

Here is how it might start. You do not need to understand it yet.

```python
rows = [4, 16, 16, 16, 1]
numbers = sum(a * b + b for a, b in zip(rows, rows[1:]))
print(numbers)
```

> <span style="color:#D9660B">**Wonder about this:**</span>
>
> - Why not make the stack 50 rows deep?
> - How would you know the app learned leaves, and did not memorise its practice photos?

---

### <span style="color:#2F7DDE">Think It Through</span>

There is no wrong first try. Keep your guesses for the session.

**1. Mint and tulsi both have jagged edges. Which pair of clues could tell them apart?**
Hint: Look for a clue that matters only when another clue is there.

**2. An app scores 100% on its 200 practice photos but 70% on new ones. What went wrong?**
Hint: Think of a student who learns the answer key by heart.

**3. A stack of 3 middle rows has 6 times the numbers of a stack with 1. When is that worth it?**
Hint: Compare how hard the two tasks are.

---

### <span style="color:#2F7DDE">One Question to Carry Into the Session</span>

> <span style="color:#2F7DDE">**Why do stacked rows of checkers spot patterns that one formula misses?**</span>
>
> And how deep is deep enough when you have only 150 examples?
