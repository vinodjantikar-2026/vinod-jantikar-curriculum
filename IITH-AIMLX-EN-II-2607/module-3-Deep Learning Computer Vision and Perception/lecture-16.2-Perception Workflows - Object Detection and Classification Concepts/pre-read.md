## <span style="color:#2F7DDE">Perception Workflows - Object Detection and Classification Concepts</span>

### <span style="color:#2F7DDE">Mental Map</span>

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 45, 'rankSpacing': 55, 'padding': 20}}}%%
flowchart TB
  CUR["<b>Current Session</b><br/>Perception Workflows - Object Detection and Classification Concepts"]
  Q["<b>The Big Question</b><br/><i>What must a camera tell a machine, beyond a name, before the machine can act safely?</i>"]
  CV["<b>Course use case</b><br/>Find each person, parcel and trolley in 120 warehouse frames, so a robot cart knows when to stop"]
  RL["<b>Real-world example</b><br/>A friend standing behind your car, calling out what is there while you reverse"]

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

Have you ever wondered why "there is a cycle!" is not enough help when you reverse a car?

By the end of this session, you will be able to:

- <span style="color:#D9660B">**Identify**</span> 3 ways a helper can find objects, from checking spot by spot to one quick look.
- <span style="color:#D9660B">**Interpret**</span> a guess such as "cycle, 96% sure", and one such as "cycle, 6% sure".
- <span style="color:#D9660B">**Use**</span> a helper who was trained elsewhere to name an object in your own photo.
- <span style="color:#D9660B">**Differentiate**</span> 3 answers: what it is, where it is, and its exact outline.
- <span style="color:#D9660B">**Justify**</span> a choice to stop, steer or keep going from what the helper reports.

> <span style="color:#2F7DDE">**Topics you will meet:**</span> image classification, object detection, segmentation, visual perception pipelines, pre-trained models such as MobileNet, confidence scores, and transfer learning.
>
> Join the session to learn each of these in detail.

---

### <span style="color:#2F7DDE">Why You Are Learning This Topic</span>

You are reversing your car into a tight parking spot. Your friend stands behind it and shouts, "Cycle!" You brake hard. Is it behind the left wheel, or 5 metres away? "Left side, 1 metre," your friend adds, and now you know how to steer.

<span style="color:#D9660B">**Object detection**</span> means finding each object in a photo, with its name and its place.

In your course, you will turn camera frames into names, places and safe actions.

> <span style="color:#2F7DDE">**Think about it:**</span> Which word helped you steer: "cycle" or "left"?

---

### <span style="color:#2F7DDE">The Reversing Car Puzzle</span>

Your friend calls out 4 objects while you reverse.

| What | Where | How sure | What you do |
|:----:|:-----:|:--------:|:-----------:|
| Cycle | Left side, 1 metre | 95% | Steer right |
| Child | On the footpath, 6 metres | 98% | ? |
| Child | Right behind you | 60% | ? |
| Flower pot | Right side, 4 metres | 90% | Keep going |

<span style="color:#D9660B">**What you want to happen:**</span>

- You stop for a child who is in your path.
- You keep moving when the path is clear.
- You hear about each object once, not 8 times.

Here is how it might start. You do not need to understand it yet.

```python
seen = [("child", "footpath", 0.98), ("child", "behind", 0.60)]
for name, place, sure in seen:
    print(name, place, "STOP" if place == "behind" else "GO")
```

> <span style="color:#D9660B">**Wonder about this:**</span>
>
> - Why might the 60% report matter more than the 98% one?
> - When would you need the exact outline of the cycle, not only its place?

---

### <span style="color:#2F7DDE">Think It Through</span>

There is no wrong first try. Keep your guesses for the session.

**1. Your friend agrees to speak only when 99% sure. Is that safer?**
Hint: Look at the third row of the table.

**2. Your friend calls "cycle!" 3 times for the same cycle. How could you tell it is one cycle?**
Hint: Compare the places in the 3 calls.

**3. A new helper has guided cars for 10 years in a different city. What do they already know?**
Hint: Think about what looks the same in both cities, and what does not.

---

### <span style="color:#2F7DDE">One Question to Carry Into the Session</span>

> <span style="color:#2F7DDE">**How does a machine turn one camera picture into "stop", "steer" or "go"?**</span>
>
> And when it is only 60% sure, what should it do?
