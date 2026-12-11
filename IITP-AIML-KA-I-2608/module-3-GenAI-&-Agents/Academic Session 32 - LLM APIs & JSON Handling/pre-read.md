## <span style="color:#2F7DDE">LLM APIs &amp; JSON Handling</span>

### <span style="color:#2F7DDE">Mental Map</span>

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 45, 'rankSpacing': 55, 'padding': 20}}}%%
flowchart TB
  CUR["<b>Current Session</b><br/>LLM APIs &amp; JSON Handling"]
  Q["<b>The Big Question</b><br/><i>How does your code ask a text tool a question and read the answer it sends back?</i>"]
  CV["<b>Course use case</b><br/>Send a support question to a text tool from Python and pull the reply out of a 25-line response"]
  RL["<b>Real-world example</b><br/>A college library counter that checks your card and hands back a labelled receipt"]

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

Have you ever wondered how a library counter knows the book is yours to borrow?

By the end of this session, you will be able to:

- <span style="color:#D9660B">**Identify**</span> the 3 labelled lines on a library receipt: status, book and due date.
- <span style="color:#D9660B">**Explain**</span> why your card number stays in your wallet, never on a notice board.
- <span style="color:#D9660B">**Use**</span> a request slip and your card to borrow "Wings of Fire".
- <span style="color:#D9660B">**Determine**</span> the due date on a receipt that holds 8 labelled lines.
- <span style="color:#D9660B">**Trace**</span> each refused slip back to its cause: no card, a misspelt title or a 6th request.

> <span style="color:#2F7DDE">**Topics you will meet:**</span> API calls, authentication, request and response, and JSON parsing.
>
> Join the session to learn each of these in detail.

---

### <span style="color:#2F7DDE">Why You Are Learning This Topic</span>

You walk up to the college library counter with a slip that says "Wings of Fire". The librarian asks for your card first. You show it, and the librarian hands back a printed receipt. It lists the status, the book and the due date on labelled lines. You skip the rest and read the one line you need.

An <span style="color:#D9660B">**API**</span> means a counter where one program sends a request and another program sends back a reply.

In your course, your Python code will ask a text tool for answers at a counter like this.

> <span style="color:#2F7DDE">**Think about it:**</span> What could go wrong if a classmate copied your card number?

---

### <span style="color:#2F7DDE">The Library Counter Puzzle</span>

Here are 4 slips handed to the counter in one day.

| Your slip | Card shown | Counter's reply |
|:---------:|:----------:|:---------------:|
| "Wings of Fire" | Yes | status: issued, due: 24 Dec |
| "Wings of Fire" | No | status: refused, reason: no card |
| "Wngs of Fire" | Yes | status: refused, reason: not found |
| 6th slip of the day | Yes | status: refused, reason: limit is 5 a day |

<span style="color:#D9660B">**What you want to happen:**</span>

- Every slip gets a clear yes or no, with a reason.
- Only you can borrow on your card.
- You find the due date in a second, even on a long receipt.

Here is how it might start. You do not need to understand it yet.

```python
import json
receipt = json.loads('{"status": "issued", "book": "Wings of Fire", "due": "24 Dec"}')
print(receipt["due"])
```

> <span style="color:#D9660B">**Wonder about this:**</span>
>
> - Why does the counter reply in labelled lines, not a friendly paragraph?
> - When a slip is refused, how do you tell your mistake from the counter's?

---

### <span style="color:#2F7DDE">Think It Through</span>

There is no wrong first try. Keep your guesses for the session.

**1. Your slip says "Wngs of Fire" and the counter says "not found". Whose mistake is it?**
Hint: Compare your slip with the book's real title.

**2. You pin your card number on the class notice board to save time. What could go wrong?**
Hint: Think about who else reads that board.

**3. A receipt has 8 labelled lines. How would you find the due date without reading all 8?**
Hint: Look for the label, not the position.

---

### <span style="color:#2F7DDE">One Question to Carry Into the Session</span>

> <span style="color:#2F7DDE">**How does your code ask a text tool for an answer, and read the reply it gets back?**</span>
>
> And when the reply says no, how do you find out why?
