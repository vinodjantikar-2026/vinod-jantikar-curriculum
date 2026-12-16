## <span style="color:#2F7DDE">Training and Evaluating a Deep Learning Model</span>

### <span style="color:#2F7DDE">Mental Map</span>

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 45, 'rankSpacing': 55, 'padding': 20}}}%%
flowchart TB
  CUR["<b>Current Session</b><br/>Training and Evaluating a Deep Learning Model"]
  Q["<b>The Big Question</b><br/><i>How do you know a model will do well on data it has never seen?</i>"]
  CV["<b>Course use case</b><br/>Train a network on 120 scooters, test it on 30 unseen ones, and catch the epoch it starts to memorise"]
  RL["<b>Real-world example</b><br/>A student preparing for a board exam with 10 years of past papers"]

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

Have you ever wondered why a top score on past papers can still end in a low exam mark?

By the end of this session, you will be able to:

- <span style="color:#D9660B">**Name**</span> the 3 piles of papers: practice papers, mock tests and the final exam.
- <span style="color:#D9660B">**Interpret**</span> a mock-test score of 42 out of 50 on papers you never saw.
- <span style="color:#D9660B">**Use**</span> 2 lines on one chart to follow practice and mock scores across 8 weeks.
- <span style="color:#D9660B">**Examine**</span> the week when practice scores keep rising but mock scores start to fall.
- <span style="color:#D9660B">**Justify**</span> covering half your notes at random during practice.

> <span style="color:#2F7DDE">**Topics you will meet:**</span> training history plots, validation loss, held-out test sets, test accuracy, overfitting and dropout.
>
> Join the session to learn each of these in detail.

---

### <span style="color:#2F7DDE">Why You Are Learning This Topic</span>

Your board exam is 8 weeks away, and you have 10 years of past papers. You solve one paper each evening and mark it yourself. By week 7, you score 96% and remember every answer. Then your teacher hands you a mock test you have never seen. You score 71%, lower than in week 5.

<span style="color:#D9660B">**Overfitting**</span> means learning the practice papers so closely that you do worse on new ones.

In your course, you will train a network and test it on data it never saw.

> <span style="color:#2F7DDE">**Think about it:**</span> Which score would you show your parents: 96% or 71%?

---

### <span style="color:#2F7DDE">The Past Papers Puzzle</span>

Here are your scores across 8 weeks of practice.

| Week | Practice papers (%) | Mock test (%) |
|:----:|:-------------------:|:-------------:|
| 1 | 55 | 52 |
| 3 | 72 | 68 |
| 5 | 85 | 76 |
| 7 | 96 | 71 |
| 8 | 99 | 66 |

<span style="color:#D9660B">**What you want to happen:**</span>

- Your mock score keeps climbing with your practice score.
- You stop drilling old papers before your mock score drops.
- Your final exam mark lands close to your last mock score.

Here is how it might start. You do not need to understand it yet.

```python
practice = [55, 72, 85, 96, 99]
mock = [52, 68, 76, 71, 66]
print([p - m for p, m in zip(practice, mock)])
```

> <span style="color:#D9660B">**Wonder about this:**</span>
>
> - Why keep the final exam papers out of your practice pile?
> - Is one mock test of 50 marks enough to trust?

---

### <span style="color:#2F7DDE">Think It Through</span>

There is no wrong first try. Keep your guesses for the session.

**1. Your practice score is 99% but your mock score is 66%. Which number tells you more about the exam?**
Hint: Ask which papers you had seen before.

**2. In which week would you have stopped drilling the same papers?**
Hint: Look for the week your mock score was highest.

**3. Why would covering half your notes at random help you on new papers?**
Hint: Think about leaning on one memorised cue.

---

### <span style="color:#2F7DDE">One Question to Carry Into the Session</span>

> <span style="color:#2F7DDE">**How can you tell when a model is learning, and when it is only memorising?**</span>
>
> And what can you change in training to stop it memorising?
