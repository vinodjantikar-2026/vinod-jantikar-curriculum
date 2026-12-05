## <span style="color:#2F7DDE">LLM Foundations &amp; Token Mechanics</span>

### <span style="color:#2F7DDE">Mental Map</span>

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 45, 'rankSpacing': 55, 'padding': 20}}}%%
flowchart TB
  CUR["<b>Current Session</b><br/>LLM Foundations &amp; Token Mechanics"]
  Q["<b>The Big Question</b><br/><i>How does a text tool pick its next word, and why is it sometimes confidently wrong?</i>"]
  CV["<b>Course use case</b><br/>Count the tokens in a 200-word support prompt and compare replies at 2 temperature settings"]
  RL["<b>Real-world example</b><br/>A phone keyboard that suggests your next word as you type a message"]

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

Have you ever wondered how your phone keyboard knows the word you want next?

By the end of this session, you will be able to:

- <span style="color:#D9660B">**Identify**</span> the 1 suggestion out of 4 that states a made-up fact with full confidence.
- <span style="color:#D9660B">**Explain**</span> why a keyboard that sees only your last 8 words forgets a cafe name typed 30 words back.
- <span style="color:#D9660B">**Estimate**</span> the text pieces in a 45-letter message, at about 4 letters per piece.
- <span style="color:#D9660B">**Use**</span> a boldness dial to make the keyboard pick "party" every time, or "moon" once in a while.
- <span style="color:#D9660B">**Examine**</span> 5 finished messages and sort the sensible ones from the random ones.

> <span style="color:#2F7DDE">**Topics you will meet:**</span> tokens, context windows, temperature, probabilistic generation, and hallucination.
>
> Join the session to learn each of these in detail.

---

### <span style="color:#2F7DDE">Why You Are Learning This Topic</span>

You type "Happy birthday, see you at the" to a friend. Before you finish, your keyboard offers "party". You did not teach it that word. It has seen millions of messages, so it guesses what usually comes next. Most days it guesses right, but once in a while it offers something odd.

A <span style="color:#D9660B">**token**</span> means a piece of text, a whole word or part of one, that a text tool reads.

In your course, you will count tokens and tune the same guessing on a much larger text tool.

> <span style="color:#2F7DDE">**Think about it:**</span> Why does the keyboard offer "party" before "station"?

---

### <span style="color:#2F7DDE">The Keyboard Puzzle</span>

Here are the keyboard's chances for the word after "see you at the".

| Next word | Chance out of 100 |
|:---------:|:-----------------:|
| party | 50 |
| cafe | 25 |
| station | 15 |
| office | 9 |
| moon | 1 |

<span style="color:#D9660B">**What you want to happen:**</span>

- The keyboard offers the word you meant on most messages.
- It still knows the plan you typed 3 messages back.
- It never offers a made-up time or place as a fact.

Here is how it might start. You do not need to understand it yet.

```python
prompt = "Happy birthday, see you at the party tonight!"
print(len(prompt.split()), "words")
print(round(len(prompt) / 4), "tokens, roughly")
```

> <span style="color:#D9660B">**Wonder about this:**</span>
>
> - Should the keyboard always pick the word with the top chance?
> - Why would a long message cost more to handle than a short one?

---

### <span style="color:#2F7DDE">Think It Through</span>

There is no wrong first try. Keep your guesses for the session.

**1. The keyboard offers "moon" after "see you at the". Is it broken, or did it take a chance?**
Hint: Look at the number next to "moon" in the table.

**2. You typed the cafe name 30 words ago. Why does the keyboard not offer it now?**
Hint: Count how far back it can still see.

**3. The keyboard finishes your message with "Cafe Mocha opens at 6 am". Is that true?**
Hint: Ask yourself whether it checked the cafe, or only picked likely words.

---

### <span style="color:#2F7DDE">One Question to Carry Into the Session</span>

> <span style="color:#2F7DDE">**How does a text tool choose each next word, one piece at a time?**</span>
>
> And how can you tell when its confident answer is made up?
