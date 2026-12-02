## <span style="color:#2F7DDE">End-to-End ML Workflow</span>

### <span style="color:#2F7DDE">Mental Map</span>

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 45, 'rankSpacing': 55, 'padding': 20}}}%%
flowchart TB
  CUR["<b>Current Session</b><br/>End-to-End ML Workflow"]
  Q["<b>The Big Question</b><br/><i>How do you turn a messy sheet of records into a decision someone can act on?</i>"]
  CV["<b>Course use case</b><br/>Take 3,000 raw customer rows through cleaning, training and testing, then write a 1-page summary"]
  RL["<b>Real-world example</b><br/>A gym owner who wants to know which of 300 members will not renew next month"]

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

Have you ever wondered how a gym knows to call you the week before your plan runs out?

By the end of this session, you will be able to:

- <span style="color:#D9660B">**Identify**</span> the 2 problems in the gym sign-up sheet: a blank age and a plan typed 2 ways.
- <span style="color:#D9660B">**Calculate**</span> visits per week for each member from 4 weeks of door check-ins.
- <span style="color:#D9660B">**Examine**</span> your guesses against 40 members whose renewal you already know.
- <span style="color:#D9660B">**Justify**</span> which 10 members the owner should call first, in words the owner understands.
- <span style="color:#D9660B">**Design**</span> the 5 steps that take a raw sign-up sheet all the way to the owner's call list.

> <span style="color:#2F7DDE">**Topics you will meet:**</span> pipeline building, model training, model evaluation, and reporting results.
>
> Join the session to learn each of these in detail.

---

### <span style="color:#2F7DDE">Why You Are Learning This Topic</span>

Your neighbourhood gym has 300 members. Last month, 45 of them did not renew. The owner wants to call members before they leave. You have the sign-up sheet and the door check-in log. But the sheet has blank ages, and the plan column is typed 2 different ways.

A <span style="color:#D9660B">**pipeline**</span> means a fixed list of steps that every row of data passes through, in the same order.

In your course, you will join your earlier steps into one pipeline and report what it finds.

> <span style="color:#2F7DDE">**Think about it:**</span> If the owner cannot read your results, did your work help the gym?

---

### <span style="color:#2F7DDE">The Gym Renewal Puzzle</span>

Here are 5 rows from the gym records.

| Member | Age on form | Check-ins in last 4 weeks | Plan | Renewed last time? |
|:------:|:-----------:|:-------------------------:|:----:|:------------------:|
| Asha | 29 | 14 | Monthly | Yes |
| Ravi | (blank) | 2 | Monthly | No |
| Meena | 41 | 9 | yearly | Yes |
| Karan | 35 | 0 | monthly | Not yet known |
| Divya | 23 | 3 | Monthly | Not yet known |

<span style="color:#D9660B">**What you want to happen:**</span>

- Every new month's sheet goes through the same cleaning steps, in the same order.
- You test your guesses on members the model has not seen before.
- The owner gets a short call list with a 1-line reason for each name.

Here is how it might start. You do not need to understand it yet.

```python
pipe = make_pipeline(StandardScaler(), LogisticRegression())
pipe.fit(members_train, renewed_train)
print(pipe.score(members_test, renewed_test))
```

> <span style="color:#D9660B">**Wonder about this:**</span>
>
> - Should you clean the sheet first, or add the visits-per-week column first?
> - How would you show your results to an owner who has never read a chart?

---

### <span style="color:#2F7DDE">Think It Through</span>

There is no wrong first try. Keep your guesses for the session.

**1. Ravi's age is blank. Should you delete Ravi's row, or fill in an age?**
Hint: Count the members you would lose if every row with a blank goes.

**2. You cleaned this month's sheet by hand. What happens when next month's sheet arrives?**
Hint: Think about repeating 5 steps in the same order without skipping one.

**3. Your guesses are right for 34 of 40 members. Is that enough to tell the owner?**
Hint: Think about the 6 wrong guesses. What if all 6 were members who left?

---

### <span style="color:#2F7DDE">One Question to Carry Into the Session</span>

> <span style="color:#2F7DDE">**How do you join every step, from messy records to a tested model, into one pipeline?**</span>
>
> And how do you explain what it found to someone who has never written code?
