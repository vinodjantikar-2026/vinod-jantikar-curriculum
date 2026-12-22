## <span style="color:#2F7DDE">RAG Systems &amp; Context Retrieval</span>

### <span style="color:#2F7DDE">Mental Map</span>

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 45, 'rankSpacing': 55, 'padding': 20}}}%%
flowchart TB
  CUR["<b>Current Session</b><br/>RAG Systems &amp; Context Retrieval"]
  Q["<b>The Big Question</b><br/><i>How do you make a text tool look up the facts before it answers?</i>"]
  CV["<b>Course use case</b><br/>Answer 20 questions about a company leave policy, with and without its pages, and count the correct answers"]
  RL["<b>Real-world example</b><br/>A hostel senior who opens the 40-page rule handbook before answering a new student"]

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

Have you ever wondered why a confident hostel senior can still give you the wrong gate time?

By the end of this session, you will be able to:

- <span style="color:#D9660B">**Identify**</span> why an answer failed: the wrong page was opened, or no page exists.
- <span style="color:#D9660B">**Determine**</span> which of 40 handbook pages answers the question "When does the gate close on Saturday?".
- <span style="color:#D9660B">**Use**</span> the right page inside your question, so the answer comes from the page.
- <span style="color:#D9660B">**Judge**</span> whether looking up the page gives more correct answers than memory alone.
- <span style="color:#D9660B">**Build**</span> a question desk that finds the page first and answers second.

> <span style="color:#2F7DDE">**Topics you will meet:**</span> retrieval pipeline, context injection, and accuracy improvement.
>
> Join the session to learn each of these in detail.

---

### <span style="color:#2F7DDE">Why You Are Learning This Topic</span>

It is your first Saturday in the hostel, and you want to watch a late film. You ask a senior when the gate closes. "10 pm, I think," comes the confident reply. You skip the film. Later, you open the hostel handbook, and page 12 says 11 pm.

<span style="color:#D9660B">**Retrieval-augmented generation (RAG)**</span> means finding the right page first, then writing an answer from it.

In your course, you will make a text tool read the right page before it replies.

> <span style="color:#2F7DDE">**Think about it:**</span> How could the senior have sounded less sure and been more correct?

---

### <span style="color:#2F7DDE">The Hostel Handbook Puzzle</span>

A new student asks 4 questions. The senior answers from memory first, then with the handbook.

| Question | From memory | Page opened | With the handbook |
|:--------:|:-----------:|:-----------:|:-----------------:|
| When does the gate close on Saturday? | "10 pm, I think." | Page 12: gate times | "11 pm, see page 12." |
| Can I keep a kettle in my room? | "Yes, everyone does." | Page 7: room rules | "No, see page 7." |
| Can my brother stay overnight? | "Yes, for 2 nights." | Page 31: laundry times | "The laundry shuts at 8 pm." |
| Can I keep a pet fish? | "Sure, why not?" | No page found | "The handbook does not say." |

<span style="color:#D9660B">**What you want to happen:**</span>

- Every answer comes from a page, and you can check that page yourself.
- The right page is opened, out of all 40.
- When no page has the answer, you are told so.

Here is how it might start. You do not need to understand it yet.

```python
page = "Page 12: On Saturday, the gate closes at 11 pm."
question = "When does the gate close on Saturday?"
print(f"Answer using only this page.\n{page}\nQuestion: {question}")
```

> <span style="color:#D9660B">**Wonder about this:**</span>
>
> - The senior had the handbook open, so why did the overnight guest question still go wrong?
> - Is "The handbook does not say" a failure, or a correct answer?

---

### <span style="color:#2F7DDE">Think It Through</span>

There is no wrong first try. Keep your guesses for the session.

**1. Why not read all 40 pages aloud for every question?**
Hint: Think about the time it takes, and how hard it is to spot one line.

**2. The gate time changes to 10:30 pm, but page 12 is not updated. What will the senior say?**
Hint: The answer can only be as fresh as the page.

**3. How would you prove that the handbook helps the senior?**
Hint: Ask the same questions twice, and count something each time.

---

### <span style="color:#2F7DDE">One Question to Carry Into the Session</span>

> <span style="color:#2F7DDE">**How do you make a text tool find the right page before it answers?**</span>
>
> And when an answer is wrong, how do you tell a bad page from a bad reading of it?
