## <span style="color:#2F7DDE">How Neural Networks Learn - Training Basics</span>

### <span style="color:#2F7DDE">Mental Map</span>

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 45, 'rankSpacing': 55, 'padding': 20}}}%%
flowchart TB
  CUR["<b>Current Session</b><br/>How Neural Networks Learn - Training Basics"]
  Q["<b>The Big Question</b><br/><i>How does a model find its right numbers by shrinking its own misses?</i>"]
  CV["<b>Course use case</b><br/>Teach a model to price 120 auto rides, one small fix at a time"]
  RL["<b>Real-world example</b><br/>A phone that learns how bright you like your screen from your slider nudges"]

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

Have you ever wondered how your phone learns how bright you like your screen?

By the end of this session, you will be able to:

- <span style="color:#D9660B">**Explain**</span> why one score that adds up squared misses tells you how wrong a guess is.
- <span style="color:#D9660B">**Describe**</span> how a guess walks downhill toward the right answer, one small fix at a time.
- <span style="color:#D9660B">**Predict**</span> what happens to a guess when each fix is far too big.
- <span style="color:#D9660B">**Calculate**</span> the average squared miss for 4 brightness guesses.
- <span style="color:#D9660B">**Compare**</span> a tiny fix size with a large one after 30 rounds of practice.
- <span style="color:#D9660B">**Judge**</span> which fix size a phone should use, and why.

> <span style="color:#2F7DDE">**Topics you will meet:**</span> loss, mean squared error, gradient descent, learning rate, epochs, training a model in Keras.
>
> Join the session to learn each of these in detail.

---

### <span style="color:#2F7DDE">Why You Are Learning This Topic</span>

Each morning on the bus, you push the slider up. Each night, you pull it down. After two weeks, you stop. The phone now sets the screen the way you like it. Nobody typed a rule into it.

<span style="color:#D9660B">**Training**</span> means letting a model guess, scoring its misses, and nudging its numbers to shrink them.

In your course, you will train a model to price auto rides and watch its misses shrink.

> <span style="color:#2F7DDE">**Think about it:**</span> If the phone jumped all the way to your last setting each time, what could go wrong?

---

### <span style="color:#2F7DDE">The Screen Brightness Puzzle</span>

Here are 4 places, the phone's guess and your setting.

| Place | Light around you | Phone's guess | What you set | Miss |
|:-----:|:----------------:|:-------------:|:------------:|:----:|
| Morning bus | Bright sun | 60% | 80% | +20 |
| Office desk | Indoor lights | 50% | 40% | −10 |
| Evening cafe | Dim | 35% | 40% | +5 |
| Bed at night | Dark | 25% | 10% | −15 |

<span style="color:#D9660B">**What you want to happen:**</span>

- The phone's guesses land close to your setting within a week.
- One odd, sunny day does not throw its guesses far off.
- The screen never flips between too bright and too dim.

Here is how it might start. You do not need to understand it yet.

```python
import numpy as np
misses = np.array([20, -10, 5, -15])
print((misses ** 2).mean())
```

> <span style="color:#D9660B">**Wonder about this:**</span>
>
> - Why square each miss instead of adding the misses as they are?
> - How big should each nudge be?

---

### <span style="color:#2F7DDE">Think It Through</span>

There is no wrong first try. Keep your guesses for the session.

**1. The misses are +20, −10, +5 and −15. They add up to 0. Does that mean the phone is perfect?**
Hint: Look at each miss on its own.

**2. On the bus, the phone guessed 60% and you set 80%. Should its next guess be 62%, 80% or 100%?**
Hint: Think about what one sunny morning tells the phone.

**3. After 10 days, the guesses barely change. Has the phone learned, or has it stopped too early?**
Hint: Track the miss score day by day.

---

### <span style="color:#2F7DDE">One Question to Carry Into the Session</span>

> <span style="color:#2F7DDE">**How does a model find its right numbers by shrinking its own misses, one step at a time?**</span>
>
> And what goes wrong if each step is far too big?
