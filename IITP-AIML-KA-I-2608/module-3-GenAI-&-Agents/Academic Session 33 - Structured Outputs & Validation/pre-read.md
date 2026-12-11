## <span style="color:#2F7DDE">Structured Outputs &amp; Validation</span>

### <span style="color:#2F7DDE">Mental Map</span>

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 45, 'rankSpacing': 55, 'padding': 20}}}%%
flowchart TB
  CUR["<b>Current Session</b><br/>Structured Outputs &amp; Validation"]
  Q["<b>The Big Question</b><br/><i>How do you get a text tool to answer in fixed boxes that a program can trust?</i>"]
  CV["<b>Course use case</b><br/>Turn 30 support emails into records with name, issue and urgency, and catch every broken one"]
  RL["<b>Real-world example</b><br/>A family wedding where every guest reply must fit 3 boxes before the caterer gets a plate count"]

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

Have you ever wondered how a wedding caterer knows the exact count of veg plates to cook?

By the end of this session, you will be able to:

- <span style="color:#D9660B">**List**</span> the 3 boxes every reply card needs: name, guest count and meal.
- <span style="color:#D9660B">**Explain**</span> why "Reply as: name, count, veg or non-veg" gets neater replies than "Will you come?".
- <span style="color:#D9660B">**Apply**</span> 3 rules to 4 guest replies and mark which ones pass.
- <span style="color:#D9660B">**Examine**</span> a broken reply and spot whether a box is missing, mistyped or off the list.
- <span style="color:#D9660B">**Justify**</span> asking a guest again instead of guessing their count.
- <span style="color:#D9660B">**Plan**</span> how checked replies become one plate count for 120 guests.

> <span style="color:#2F7DDE">**Topics you will meet:**</span> JSON schema, output control, and validation techniques.
>
> Join the session to learn each of these in detail.

---

### <span style="color:#2F7DDE">Why You Are Learning This Topic</span>

Your cousin's wedding is 3 weeks away, and you collect the guest replies. Guests text back in every style: "Coming!", "2 of us, veg" or a voice note. The caterer needs one thing: a count of veg and non-veg plates. So you send a card with 3 boxes to fill. Now most replies fit, and the broken ones stand out at once.

A <span style="color:#D9660B">**structured output**</span> means an answer that fits fixed, labelled boxes, so a program can read it.

In your course, you will make a text tool fill fixed boxes and check every answer before you use it.

> <span style="color:#2F7DDE">**Think about it:**</span> What should you do with a reply that says only "Coming with family!"?

---

### <span style="color:#2F7DDE">The Wedding Reply Puzzle</span>

Here are 4 guest replies after you sent the 3-box card.

| Guest reply | Name | Count | Meal | Ready for the caterer? |
|:-----------:|:----:|:-----:|:----:|:----------------------:|
| "Ravi, 3, veg" | Ravi | 3 | veg | Yes |
| "Coming with family!" | (empty) | (empty) | (empty) | No |
| "Anita, two, non-veg" | Anita | two | non-veg | No |
| "Joseph, 2, Chinese" | Joseph | 2 | Chinese | No |

<span style="color:#D9660B">**What you want to happen:**</span>

- Every reply fills the same 3 boxes.
- A broken reply is caught before it reaches the caterer.
- The caterer gets a plate count that adds up.

Here is how it might start. You do not need to understand it yet.

```python
reply = {"name": "Anita", "guests": "two", "meal": "non-veg"}
print(isinstance(reply["guests"], int))
print(reply["meal"] in ["veg", "non-veg"])
```

> <span style="color:#D9660B">**Wonder about this:**</span>
>
> - You asked for a number, so why might a guest still write "two"?
> - Should you guess a missing count, or ask the guest again?

---

### <span style="color:#2F7DDE">Think It Through</span>

There is no wrong first try. Keep your guesses for the session.

**1. Joseph's meal box says "Chinese". Which rule would catch it?**
Hint: Look at the choices the card allows.

**2. A guest writes "3 adults, 2 kids" in the count box. How would you change the card?**
Hint: Think about what the caterer counts.

**3. 118 of 120 replies pass. Do you send the plate count now, or wait?**
Hint: Weigh a 2-plate gap against the days left before the wedding.

---

### <span style="color:#2F7DDE">One Question to Carry Into the Session</span>

> <span style="color:#2F7DDE">**How do you make a text tool answer in a fixed shape, and catch it when it does not?**</span>
>
> And what should your program do with an answer that breaks the rules?
