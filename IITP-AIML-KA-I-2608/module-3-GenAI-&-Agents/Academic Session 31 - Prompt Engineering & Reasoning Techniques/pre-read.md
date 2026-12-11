## <span style="color:#2F7DDE">Prompt Engineering &amp; Reasoning Techniques</span>

### <span style="color:#2F7DDE">Mental Map</span>

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 45, 'rankSpacing': 55, 'padding': 20}}}%%
flowchart TB
  CUR["<b>Current Session</b><br/>Prompt Engineering &amp; Reasoning Techniques"]
  Q["<b>The Big Question</b><br/><i>How does the way you ask change the answer a text tool gives you?</i>"]
  CV["<b>Course use case</b><br/>Write 3 prompts that tag 50 product reviews as happy or unhappy, and compare which gets most right"]
  RL["<b>Real-world example</b><br/>A grocery shop owner teaching a new helper to answer text-message orders"]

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

Have you ever wondered why a new shop helper gets one order right and fumbles the next?

By the end of this session, you will be able to:

- <span style="color:#D9660B">**Use**</span> 2 past replies as samples to match the shop's polite tone.
- <span style="color:#D9660B">**Determine**</span> Meena's correct total by asking for the bill line by line.
- <span style="color:#D9660B">**Compare**</span> a plain request with 3 other ways of asking, and pick the reply customers trust.
- <span style="color:#D9660B">**Critique**</span> a first reply and fix your request until it is ready to send.
- <span style="color:#D9660B">**Design**</span> a fill-in message to reuse for all 40 orders a day.

> <span style="color:#2F7DDE">**Topics you will meet:**</span> zero-shot prompting, few-shot prompting, chain-of-thought prompting, and prompt templates.
>
> Join the session to learn each of these in detail.

---

### <span style="color:#2F7DDE">Why You Are Learning This Topic</span>

A new helper at your family's grocery shop answers text orders. You say, "Reply to Meena's order." The helper sends "ok will send", with no total. You paste 2 old replies, and the tone matches the shop at once. But the bill is ₹20 too high. Asked to work it out line by line, the helper gets it right.

A <span style="color:#D9660B">**prompt**</span> means the message you type to tell a text tool what to do.

In your course, you will write prompts and compare which way of asking works best.

> <span style="color:#2F7DDE">**Think about it:**</span> Why did 2 old replies change the helper's tone so fast?

---

### <span style="color:#2F7DDE">The Grocery Order Puzzle</span>

Meena orders 3 kg rice at ₹52 per kg and 2 milk packets at ₹30. Delivery is free above ₹200, else ₹20.

| How you ask the helper | What the helper sends back |
|:----------------------:|:--------------------------:|
| "Reply to Meena's order." | "ok will send" |
| "Reply like these 2 past replies." | "Hello Meena ji, order packed. Total ₹236." |
| "Work out the bill line by line." | "Rice ₹156 + milk ₹60 = ₹216. Free delivery. Total ₹216." |
| "Fill in: Hello ___, total ₹___." | "Hello Meena, total ₹216." |

<span style="color:#D9660B">**What you want to happen:**</span>

- Every reply greets the customer by name in your shop's tone.
- Every total is correct, with the delivery rule applied.
- You write the request once and reuse it for all 40 orders.

Here is how it might start. You do not need to understand it yet.

```python
form = "Customer: {name}. Order: {items}. Work out the bill line by line, then reply politely."
prompt = form.format(name="Meena", items="3 kg rice, 2 packets milk")
print(prompt)
```

> <span style="color:#D9660B">**Wonder about this:**</span>
>
> - Why did the sample replies fix the tone but not the bill?
> - When should you stop fixing your request and send the reply?

---

### <span style="color:#2F7DDE">Think It Through</span>

There is no wrong first try. Keep your guesses for the session.

**1. The helper replies "ok will send". What was missing from your request?**
Hint: What can a new helper not guess about your shop?

**2. Ravi orders 4 loaves of bread at ₹45 each. Should the helper add ₹20 for delivery?**
Hint: Work out the bill line by line before you check the rule.

**3. Your fill-in message fails for an order with 6 items. What would you change?**
Hint: Look at which blanks the message gives the helper.

---

### <span style="color:#2F7DDE">One Question to Carry Into the Session</span>

> <span style="color:#2F7DDE">**How can you change the way you ask so a text tool gets it right the first time?**</span>
>
> And when it still gets it wrong, what do you fix first?
