## <span style="color:#2F7DDE">Embeddings &amp; Vector Search</span>

### <span style="color:#2F7DDE">Mental Map</span>

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 45, 'rankSpacing': 55, 'padding': 20}}}%%
flowchart TB
  CUR["<b>Current Session</b><br/>Embeddings &amp; Vector Search"]
  Q["<b>The Big Question</b><br/><i>How can a computer find what you mean when your words do not match?</i>"]
  CV["<b>Course use case</b><br/>Search 200 help articles by meaning, so a question about a failed login finds the password reset page"]
  RL["<b>Real-world example</b><br/>A railway lost-and-found desk that matches your description to 300 item cards"]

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

Have you ever wondered how a lost-and-found clerk finds your flask when the card says "bottle"?

By the end of this session, you will be able to:

- <span style="color:#D9660B">**Explain**</span> why a word search for "blue flask" misses the card "navy steel bottle".
- <span style="color:#D9660B">**Use**</span> a list of numbers to stand for the meaning of each item card.
- <span style="color:#D9660B">**Calculate**</span> how close a flask is to a bottle, a tiffin box and an umbrella.
- <span style="color:#D9660B">**Determine**</span> the top 2 cards to show first, ranked from closest to farthest.
- <span style="color:#D9660B">**Build**</span> a searchable store of item cards that finds matches by meaning.

> <span style="color:#2F7DDE">**Topics you will meet:**</span> text embeddings, similarity, and vector databases.
>
> Join the session to learn each of these in detail.

---

### <span style="color:#2F7DDE">Why You Are Learning This Topic</span>

You leave your flask on a train and rush to the lost-and-found desk. You ask for a "blue flask". The clerk types those 2 words into a computer, and it shows a blue umbrella. Then a senior clerk thinks about what a flask is for. Your flask was there all along, on a card that says "navy steel bottle".

An <span style="color:#D9660B">**embedding**</span> means a list of numbers that stands for the meaning of a piece of text.

In your course, you will turn text into numbers like these and search it by meaning.

> <span style="color:#2F7DDE">**Think about it:**</span> What did the senior clerk know that the word search did not?

---

### <span style="color:#2F7DDE">The Lost-and-Found Puzzle</span>

The senior clerk scores each item from 0 to 10 on 2 questions. Your "blue flask" scores 9 and 1.

| Item card | Is it for drinking? | Is it for rain? |
|:---------:|:-------------------:|:---------------:|
| Navy steel bottle | 8 | 2 |
| Steel tiffin box | 5 | 1 |
| Blue umbrella | 1 | 9 |
| Brown wallet | 0 | 1 |

<span style="color:#D9660B">**What you want to happen:**</span>

- Your flask is found, even when the card uses different words.
- The closest card comes first, and the farthest comes last.
- The search stays quick with 300 cards in the store.

Here is how it might start. You do not need to understand it yet.

```python
flask, bottle, umbrella = [9, 1], [8, 2], [1, 9]
print("bottle:", flask[0] * bottle[0] + flask[1] * bottle[1])
print("umbrella:", flask[0] * umbrella[0] + flask[1] * umbrella[1])
```

> <span style="color:#D9660B">**Wonder about this:**</span>
>
> - The umbrella shares the word "blue" with your flask, so why is it the wrong match?
> - Who decides the numbers when there are 300 cards and no senior clerk?

---

### <span style="color:#2F7DDE">Think It Through</span>

There is no wrong first try. Keep your guesses for the session.

**1. A yellow raincoat scores 0 for drinking and 10 for rain. Which card is closest to it?**
Hint: Compare both of its numbers with each row of the table.

**2. A red water bottle arrives and scores 8 and 2, the same as the navy one. What would you add?**
Hint: Think of a question that tells the 2 bottles apart.

**3. You ask for a "passport", and no card is a true match. What will a closest-first list show you?**
Hint: A ranked list always has a first place.

---

### <span style="color:#2F7DDE">One Question to Carry Into the Session</span>

> <span style="color:#2F7DDE">**How can a list of numbers hold the meaning of a sentence?**</span>
>
> And how close must 2 lists be before you call them a match?
