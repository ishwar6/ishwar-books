---
title: "Recurrent Networks: Reading One Word at a Time"
label: Background
description: "How a network read a sentence before 2017: the RNN and the LSTM, one step by hand, in code against PyTorch, and a measurement of how fast a plain RNN forgets."
covers: "RNN and LSTM; Bahdanau et al. 2015, §2.1"
date: 2026-10-18
tags: [transformer, rnn, lstm, seq2seq, attention, history]
---

Read this sentence: "The keys that I left on the kitchen table this morning **are** gone." To choose "are", you must remember "keys", a word from the start. How does a network that sees one word at a time remember it?

This page is about the networks that people used before 2017, the **recurrent** ones. You will compute one by hand and measure how fast it forgets. Then you will see the repair that made it useful, the LSTM. The [Transformer](part-1-the-big-idea.md) is an answer to the problems on this page.

## The task: a sentence in, a sentence out

In 2014, the test problem of the field was **machine translation**. You give the model an English sentence, "the black cat", and it must write the French sentence, "le chat noir".

This is hard for a normal neural network. A normal network takes an input of a fixed size and gives an output of a fixed size. But sentences have different lengths. The French sentence can also have a different length from the English one, and its words can be in a different order. "Black cat" becomes "chat noir": the colour comes after the noun.

> [!DEFINITION] Token
> One unit of text that the model reads or writes. In this page's examples, a token is one word. A model changes each token into a vector (a list of numbers) before it does any calculation.

> [!DEFINITION] Sequence
> An ordered list of tokens, such as the words of a sentence. The order is important: "dog bites man" and "man bites dog" have the same words and a different meaning.

## Recurrent networks: read one word at a time

The first good answer was the **recurrent neural network** (RNN). An RNN reads the sentence from left to right, one token at each step. It keeps a vector called the **hidden state**. At each step, it mixes the new token into the hidden state. After the last token, the hidden state holds a summary of the whole sentence.

> [!DEFINITION] Hidden state
> The vector that an RNN carries from one step to the next. It is the memory of the network. Everything that the network knows about the words so far must be in this vector.

> [!PAPER] Bahdanau et al. (2015) · §2.1
> [![The RNN equation: the hidden state at time t is a function of the input at time t and the hidden state before it](/img/papers/transformer/pb-bah-rnn.png)](/img/papers/transformer/pb-bah-rnn.png)
>
> **What it says:** "The most common approach is to use an RNN such that $$h_t = f(x_t, h_{t-1})$$", where $$h_t$$ is "a hidden state at time t". The vector $$c$$ is made from the hidden states, and Sutskever et al. "used an LSTM as f".
>
> **What it means:**
>
> Think of a person who reads a sentence through a small window that shows only one word. After each word, the person updates a short note in their head. The new note depends on two things only: the word in the window now, and the note from before. That is the whole equation. $$x_t$$ is the word now, $$h_{t-1}$$ is the old note, and $$h_t$$ is the new note.
>
> Look at what the equation forces. To compute $$h_{10}$$, you need $$h_9$$. To compute $$h_9$$, you need $$h_8$$, and so on back to the first word. You cannot compute step 10 before step 9 is done. This chain is the reason RNNs are slow on modern hardware, and it is the chain that the Transformer breaks.
>
> The paper is about translation, where one network, the encoder, reads the sentence and a second one, the decoder, writes the answer. The vector $$c$$ is what the encoder gives to the decoder. In the oldest models, $$c$$ was the last hidden state, $$h_T$$. Keep this in mind, because it becomes the main problem of [the next page](tr-encoder-decoder-and-the-bottleneck.md#the-bottleneck-one-vector-for-the-whole-sentence).

{{FIG:skb_rnn|In short: an RNN keeps one note and rewrites it at each word. The red arrows are the waits, and they are the reason it is slow.}}

**The equation of an RNN.** The function $$f$$ in its most basic form is one matrix for the new token, one matrix for the old state, and a squashing function:

$$
h_t = \tanh(W x_t + U h_{t-1} + b)
$$

$$W$$ and $$U$$ are matrices of learned weights, and $$b$$ is a learned vector. $$\tanh$$ squashes each number into the range from $$-1$$ to $$1$$, so the state cannot grow without limit. The same $$W$$, $$U$$ and $$b$$ are used at every step. This is why one RNN can read a sentence of any length.

Here is one real calculation with a hidden state of 2 numbers. We start from $$h_0 = [0, 0]$$, and the word "the" has the vector $$x_1 = [1, 0]$$. With our small weights, $$W x_1 = [0.5, 0.8]$$, $$U h_0 = [0, 0]$$ and $$b = [0, 0.1]$$. The sum is $$[0.5, 0.9]$$, and $$\tanh$$ gives $$h_1 = [0.462, 0.716]$$. 

For the next word, "cat", $$x_2 = [0, 1]$$, and $$W x_2 = [-0.3, 0.2]$$. Now the old state counts too: $$U h_1 = [0.416, 0.333]$$. Here the first number is $$0.9 \times 0.462$$, and the second is $$0.1 \times 0.462 + 0.4 \times 0.716$$. With $$b$$, the sum is $$[0.116, 0.633]$$, so $$h_2 = [0.115, 0.560]$$. The code below shows all the numbers of $$W$$ and $$U$$. Part of $$h_2$$ comes from "cat", and part comes from $$h_1$$, so it still carries a trace of "the".

{{FIG:pb_timeline|From 1997 to 2017. Recurrent models read a sentence one word at a time. Attention (2015) let the model look back at every word. ConvS2S and the Transformer (2017) removed the one-word-at-a-time reading, so a computer can process all the words at once.}}

### The RNN cell in code

The equation is one line of Python. The code pieces on this page come from our script `tx_partb_scratch.py`, where `log` prints a line and `r3` rounds to 3 places. Here is the equation as a function, our **Method 1**. It takes the word vector `x`, the old state `h` and the three learned pieces, and it returns the new state:

```python
def rnn_cell(x, h, W, U, b):
    """Method 1: one step of a basic RNN, h_t = tanh(W x_t + U h_(t-1) + b)."""
    return torch.tanh(W @ x + U @ h + b)
```

The sign `@` is a matrix product in Python. `W @ x` is $$W x_t$$, and `U @ h` is $$U h_{t-1}$$. Now we give the same numbers to PyTorch's own cell, `nn.RNNCell`, our **Method 2**, and we run both on "the cat sat":

```python
W = torch.tensor([[0.5, -0.3], [0.8, 0.2]])        # input weights   (hidden 2, input 2)
U = torch.tensor([[0.9, 0.0], [0.1, 0.4]])         # state weights   (hidden 2, hidden 2)
b = torch.tensor([0.0, 0.1])                       # bias            (hidden 2,)
words = {'the': [1.0, 0.0], 'cat': [0.0, 1.0], 'sat': [1.0, 1.0]}

lib = nn.RNNCell(2, 2, nonlinearity='tanh')        # Method 2: PyTorch's cell, given the same numbers
with torch.no_grad():
    lib.weight_ih.copy_(W)
    lib.weight_hh.copy_(U)
    lib.bias_ih.copy_(b)
    lib.bias_hh.zero_()                            # PyTorch has two biases; their sum plays the role of b
```

```python
h_ours = torch.zeros(2)                            # h_0 = [0, 0]
h_lib = torch.zeros(1, 2)                          # the library wants a batch dimension: (1, 2)
with torch.no_grad():
    for w, x in words.items():
        x = torch.tensor(x)
        h_ours = rnn_cell(x, h_ours, W, U, b)                 # step t needs h from step t - 1
        h_lib = lib(x.unsqueeze(0), h_lib)
        log(f'  {w!r:6} ours h = {r3(h_ours)}   nn.RNNCell h = {r3(h_lib[0])}')
```

```text
== 1. RNN cell: our function against nn.RNNCell (same W, U, b)
  'the'  ours h = [0.462, 0.716]   nn.RNNCell h = [0.462, 0.716]
  'cat'  ours h = [0.115, 0.56]   nn.RNNCell h = [0.115, 0.56]
  'sat'  ours h = [0.295, 0.871]   nn.RNNCell h = [0.295, 0.871]
  max |ours - library| over the 3 steps: 0.0e+00
```

The first two rows are the numbers that we computed by hand. The library gives the same three states, with a difference of exactly 0. So `nn.RNNCell` is our one-line function and nothing more.

Three details in this code confuse many learners. First, PyTorch keeps two bias vectors, `bias_ih` and `bias_hh`, and adds both. They act as one $$b$$, so we put our $$b$$ in one of them and zeros in the other. Second, we give the library a **batch**, a stack of sentences, here with only one in it. So its state has the shape (1, 2), not (2,). Newer versions also take a single vector.

Third, look at the loop. The same `W`, `U` and `b` go into every step. The network does not get new weights for word 3. It only gets a new state.

> [!DEFINITION] Shape of a tensor
> The size of each axis of an array of numbers, written in brackets. A vector of 2 numbers has the shape (2,). A batch of one such vector has the shape (1, 2). A sentence of 12 tokens, each a vector of 512 numbers, has the shape (12, 512).

## Why a plain RNN forgets

An RNN learns by **backpropagation**. The error at the end of the sentence flows back through every step, and each step tells its weights how to change. To go back one step, the error is multiplied by the derivative of that step. To go back 50 steps, it is multiplied 50 times.

If each multiplication makes the signal smaller, say by a factor of 0.5, then after 50 steps the signal is $$0.5^{50} \approx 8.9 \times 10^{-16}$$. That is zero for all practical purposes. The first words of a long sentence then get no learning signal from the last words. This is the **vanishing gradient** problem.

> [!DEFINITION] Gradient
> A number for each weight that says how the error changes when that weight changes a little. Training moves each weight a small distance against its gradient. If the gradient of a step is almost zero, that step learns almost nothing.

We measured this. The run below makes an untrained RNN with a hidden state of 64 numbers. It measures how much a change at step 0 still changes the state at step $$T$$. Each point is the average of 20 random networks.

{{FIG:pb_grad|The size of the gradient from step T back to step 0, on a log scale. In a tanh RNN it falls from about 4 to 2 × 10⁻¹⁶ after 50 steps. An LSTM with its default start falls too, to about 5 × 10⁻¹¹. An LSTM whose forget gates start open falls only from 3.72 to 2.15.}}

### The vanishing gradient in code

The factor of 0.5 was only an example. Where does the real factor come from? Start with a state of one number, $$h_t = \tanh(0.5\, h_{t-1} + x_t)$$. Its derivative for the old state is $$0.5\,(1 - h_t^2)$$. At $$h_t = 0$$ that is 0.5. At $$h_t = 0.8$$ it is only $$0.5 \times 0.36 = 0.18$$.

With many numbers in the state, these factors form a matrix. Take the derivative of one step, $$h_t = \tanh(W x_t + U h_{t-1} + b)$$, with respect to the old state. The chain rule gives two factors: the derivative of $$\tanh$$, which is $$1 - \tanh^2$$, and the matrix $$U$$.

$$
\frac{\partial h_t}{\partial h_{t-1}} = \operatorname{diag}\!\left(1 - h_t^2\right) U,
\qquad
\frac{\partial h_T}{\partial h_0} = \frac{\partial h_T}{\partial h_{T-1}} \cdots \frac{\partial h_2}{\partial h_1}\,\frac{\partial h_1}{\partial h_0}
$$

Read the left formula first. $$\operatorname{diag}(1 - h_t^2)$$ is a matrix with the numbers $$1 - h_t^2$$ on its diagonal and zeros elsewhere. Each of these numbers is between 0 and 1, because $$\tanh$$ is flat when its input is large. The right formula says that the path from step 0 to step $$T$$ is a product of $$T$$ such matrices, one for each step. A product of many matrices that each shrink a vector gets very small.

Our **Method 1** builds this product by hand, one factor at each step of the loop. **Method 2** lets PyTorch's `autograd` do the same chain rule for us. If our formula is right, the two give the same numbers:

```python
# Method 1: run the loop and keep each state; then build d h_T / d h_0 as a product of T small matrices
h = torch.zeros(d, dtype=torch.float64)
J = torch.eye(d, dtype=torch.float64)              # d h_0 / d h_0 = identity
norms_hand = {}
for t in range(T):
    h = torch.tanh(Wd @ x_seq[t] + Ud @ h + bd)
    step = torch.diag(1 - h ** 2) @ Ud             # d h_t / d h_(t-1) = diag(1 - h_t^2) U   (tanh' = 1 - tanh^2)
    J = step @ J                                   # chain rule: one more factor for each step
    norms_hand[t + 1] = (torch.ones(d, dtype=torch.float64) @ J).norm().item()   # gradient of sum(h_T)

# Method 2: autograd does the same chain rule for us
norms_auto = {}
for Tm in [1, 5, 10, 20, 50]:
    h0 = torch.zeros(d, dtype=torch.float64, requires_grad=True)
    h = h0
    for t in range(Tm):
        h = torch.tanh(Wd @ x_seq[t] + Ud @ h + bd)
    g, = torch.autograd.grad(h.sum(), h0)
    norms_auto[Tm] = g.norm().item()
```

`J` holds the product so far, a 64 × 64 matrix. At each step, we compute the new factor `step` and multiply it in from the left. To turn the matrix into one number, we ask how much the sum of the 64 entries of $$h_T$$ changes. That is the row of ones times `J`. Then we take the length of that row.

```text
== 3. Vanishing gradient: multiply the step derivatives by hand, compare with autograd
   tanh RNN, hidden 64, PyTorch default start, one random network, 64-bit numbers
  T =  1: |d sum(h_T) / d h_0| by hand 2.987e+00   autograd 2.987e+00
  T =  5: |d sum(h_T) / d h_0| by hand 1.218e-01   autograd 1.218e-01
  T = 10: |d sum(h_T) / d h_0| by hand 1.367e-03   autograd 1.367e-03
  T = 20: |d sum(h_T) / d h_0| by hand 5.657e-07   autograd 5.657e-07
  T = 50: |d sum(h_T) / d h_0| by hand 9.586e-18   autograd 9.586e-18
  average shrink per step: x 0.440; |U| largest stretch (top singular value) 1.141
```

The two columns agree to all four digits. So the vanishing gradient is not a mystery inside the library. It is our product of 50 small matrices. On average, each step multiplies the signal by 0.440. Over the 49 steps from $$T = 1$$ to $$T = 50$$, that gives $$0.44^{49} \approx 3 \times 10^{-18}$$, the ratio of the last row to the first.

The last number is the trap that many learners fall into. The matrix $$U$$ alone can stretch a vector by up to 1.141, so you might expect the signal to grow. But each step also multiplies by $$1 - h_t^2$$, which is less than 1, and the stretch and the squash rarely line up. The chart is the average of 20 networks; this run is one network, so its numbers differ a little.

## LSTM: a memory with gates

The **long short-term memory** (LSTM) of Hochreiter and Schmidhuber (1997) adds a second vector, the **cell** $$c_t$$, next to the hidden state. The cell is a memory line that runs along the whole sentence. At each step, small learned switches called **gates** decide what to keep and what to add. The form below is the one in use today. Its forget gate came later, from Gers, Schmidhuber and Cummins (first in 1999, journal version in 2000):

$$
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, \qquad h_t = o_t \odot \tanh(c_t)
$$

Read it from the left. $$f_t$$ is the **forget gate**: a number from 0 to 1 for each entry of the cell. A value of 1 keeps the old memory, and 0 erases it.

$$i_t$$ is the **input gate**: how much of the new content $$\tilde{c}_t$$ to write. $$o_t$$ is the **output gate**: how much of the cell to show in the hidden state. The symbol $$\odot$$ means "multiply entry by entry". Each gate is a **sigmoid** of $$W x_t + U h_{t-1} + b$$, with its own weights. The sigmoid, $$1/(1 + e^{-z})$$, turns any number into one between 0 and 1. The new content $$\tilde{c}_t$$ is a $$\tanh$$ of the same kind of sum.

Take one entry of the cell as an example. The old memory is 2.0, the forget gate is 0.9, the input gate is 0.5 and the new content is $$-0.4$$. The new memory is $$0.9 \times 2.0 + 0.5 \times (-0.4) = 1.6$$. Most of the old value is still there.

The key is the first term. Along the cell line, the signal is multiplied only by $$f_t$$, with no squashing function. A change in $$c_{t-1}$$ also moves the gates a little through $$h_{t-1}$$, and we leave that path out here. If the forget gate learns to stay near 1, the signal survives. Compare the numbers: $$0.5^{50} \approx 10^{-15}$$, but $$0.95^{50} = 0.077$$. A forget gate of 0.95 keeps about 8% of the signal after 50 steps.

Our gradient chart shows both sides. With the default start, the forget gate is near 0.5, and the LSTM forgets almost as fast as the RNN.

When we add 3 to the bias of the forget gate, the gate starts near 0.95, because the sigmoid of 3 is 0.953. Then the signal falls only from 3.72 after 1 step to 2.15 after 50 steps. That is more than the 8% above, because the chart counts every path through the cell, not only the straight memory line. Training can learn this open gate. So an LSTM *can* remember long, but it does not do it for free.

{{FIG:skb_lstm|In short: the memory line runs straight through the cell. Three gates decide what to erase, what to add and what to show.}}

### The LSTM cell in code

An LSTM step has more lines than an RNN step, but each line is one piece of the LSTM equation. There are three gates and one piece of new content, so four parts. PyTorch stacks their weights, in the order input, forget, content, output. One matrix serves the word and one serves the old state. We add the two products and cut the result into the four parts:

```python
def lstm_cell(x, h, c, W, U, b):
    """Method 1: one LSTM step. W, U, b hold the four gates stacked in PyTorch's order: i, f, g, o."""
    z = x @ W.T + h @ U.T + b                      # (batch, 4 * hidden): all four gates in one product
    i, f, g, o = z.chunk(4, dim=-1)                # split into four (batch, hidden) pieces
    i = torch.sigmoid(i)                           # input gate: how much new content to write (0..1)
    f = torch.sigmoid(f)                           # forget gate: how much old memory to keep (0..1)
    g = torch.tanh(g)                              # the new content c~ (-1..1)
    o = torch.sigmoid(o)                           # output gate: how much of the cell to show (0..1)
    c = f * c + i * g                              # the cell line: c_t = f * c_(t-1) + i * c~
    h = o * torch.tanh(c)                          # the hidden state: h_t = o * tanh(c_t)
    return h, c, f
```

Match the last two lines with the equation. `f * c` is $$f_t \odot c_{t-1}$$, and `i * g` is $$i_t \odot \tilde{c}_t$$. In PyTorch, `*` multiplies entry by entry, which is exactly $$\odot$$. The variable `g` is the new content $$\tilde{c}_t$$; PyTorch calls it "g". The function also returns `f`, so that we can look at the forget gate.

Why `x @ W.T` and not `W @ x`? Here `x` has a batch axis in front, with the shape (batch, input). A row of numbers times the transposed matrix gives the same result as the matrix times a column. You will see this `.T` in almost all PyTorch code, and it is the first thing to check when a shape error appears.

Now Method 2. We make an `nn.LSTMCell` with 4 inputs and 3 hidden numbers, take its random weights, and run both versions for 5 steps:

```python
d_in, d_h = 4, 3
cell = nn.LSTMCell(d_in, d_h)                      # Method 2, with its own random weights
Wl, Ul = cell.weight_ih.detach(), cell.weight_hh.detach()          # (12, 4) and (12, 3): 4 gates x 3 numbers
bl = (cell.bias_ih + cell.bias_hh).detach()                         # (12,)
xs = torch.randn(5, 1, d_in)                                        # 5 steps, batch 1
h1, c1 = torch.zeros(1, d_h), torch.zeros(1, d_h)
h2, c2 = torch.zeros(1, d_h), torch.zeros(1, d_h)
with torch.no_grad():
    for t in range(5):
        h1, c1, _ = lstm_cell(xs[t], h1, c1, Wl, Ul, bl)
        h2, c2 = cell(xs[t], (h2, c2))
```

```text
== 2. LSTM cell: our function against nn.LSTMCell (input 4, hidden 3, 5 steps)
  weight_ih (12, 4)  weight_hh (12, 3)  bias (12,)  (4 gates x 3)
  ours    h_5 = [-0.076, -0.146, -0.486]  c_5 = [-0.235, -0.836, -0.774]
  library h_5 = [-0.076, -0.146, -0.486]  c_5 = [-0.235, -0.836, -0.774]
  max |ours - library|: h 0.0e+00, c 0.0e+00
  forget gate of an untrained LSTM (hidden 64): mean 0.541; with +3 on its bias: mean 0.949
```

The weight matrix has 12 rows: 4 parts times 3 hidden numbers. After 5 steps, our state and the library's state are equal to the last digit. The order of the four blocks is the most common mistake here. PyTorch uses input, forget, content, output. If you cut the blocks in another order, the code runs without an error, but the numbers are wrong.

The last line connects the code with the chart. In an untrained LSTM, the forget gate is about 0.541, so the cell loses about half of its memory at each step. We add 3 to the second quarter of the bias, which is the forget block, and the gate opens to 0.949. That is the "LSTM, forget gate open" curve of the chart.

> [!TIP] Try it yourself
> The forget gate of an LSTM stays at 0.9. How much of the signal is left after 20 steps? And after 50?
>
> <details><summary>Show the answer</summary>
>
> $$0.9^{20} = 0.12$$, so 12% is left. After 50 steps it is $$0.9^{50} = 0.005$$, half of one percent. Even a gate of 0.9 is too low for a long sentence.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **An RNN reads one token at a time:** $$h_t = \tanh(W x_t + U h_{t-1} + b)$$. Step $$t$$ must wait for step $$t-1$$.
> - **A plain RNN forgets.** The learning signal is multiplied once for each step. In our untrained network it fell from about 4 to $$2 \times 10^{-16}$$ over 50 steps.
> - **An LSTM adds a memory line and gates.** Along that line, the signal is multiplied only by the forget gate. With the gate near 0.95, our signal was still 2.15 after 50 steps.
> - **Both cells fit in a few lines.** Ours gave the same numbers as the library, with a difference of 0.

## Check yourself

<details><summary>Why can an RNN not compute all the words of a sentence at the same time?</summary>

Each state is made from the state before it. Word 10 needs the state after word 9, and that needs the state after word 8.

</details>

<details><summary>The matrix <i>U</i> can stretch a vector by 1.141. Why does the gradient still vanish?</summary>

Each step also multiplies by $$1 - h_t^2$$, which is at most 1. In our run, the two together shrank the signal to 0.44 of its size at each step, on average.

</details>

<details><summary>What does a forget gate of 1 do, and what does 0 do?</summary>

A gate of 1 keeps the old memory as it is. A gate of 0 erases it.

</details>

**Next:** two LSTMs together can translate, but [everything must pass through one small vector](tr-encoder-decoder-and-the-bottleneck.md).

## The paper and the code

`tx_partb.py` makes the gradient chart. `tx_partb_scratch.py` holds the two cells and the gradient by hand.

[Paper (arXiv 1706.03762)](https://arxiv.org/abs/1706.03762) · [LSTM, Hochreiter and Schmidhuber 1997](https://doi.org/10.1162/neco.1997.9.8.1735) · [Learning to Forget, Gers et al. 2000](https://doi.org/10.1162/089976600300015015) · [Bahdanau et al. 2015](https://arxiv.org/abs/1409.0473) · [Our code for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

<!--PAGE
slug: tr-encoder-decoder-and-the-bottleneck
title: "One Network Reads, One Network Writes"
description: "How two LSTMs translated a sentence in 2014: an encoder, a decoder and one fixed vector between them. We build a small one, and we see why one vector is too small for a long sentence."
covers: "Sutskever et al. 2014; Bahdanau et al. 2015, §1 and §2.1"
-->

Someone reads you an English sentence once. You may write one short note, and then you must give the sentence in French from the note alone. Ten words are easy. Fifty are not.

The first good neural translators worked like this. This page asks how one network can read a sentence and another can write the answer, and what gets lost between them. The reader and the writer are both **LSTMs**. An [LSTM](background-the-road-to-the-transformer.md#lstm-a-memory-with-gates) reads one word at a time and keeps what it knows in two vectors, the hidden state $$h$$ and the memory cell $$c$$.

## Sequence to sequence: one network reads, one network writes

With LSTMs, translation by one neural network became possible. The idea is to use two LSTMs. The **encoder** reads the source sentence. The **decoder** starts from the encoder's last state and writes the target sentence, one word at a time.

> [!PAPER] Sutskever et al. (2014) · Abstract
> [![The abstract of Sequence to Sequence Learning: one LSTM maps the input to a fixed vector, another LSTM decodes the output from it](/img/papers/transformer/pb-s2s-abstract.png)](/img/papers/transformer/pb-s2s-abstract.png)
>
> **What it says:** "Our method uses a multilayered Long Short-Term Memory (LSTM) to map the input sequence to a vector of a fixed dimensionality, and then another deep LSTM to decode the target sequence from the vector."
>
> **What it means:**
>
> The input sentence can have 5 words or 50. The encoder reads all of them and ends with one vector of a fixed size. In this paper, the vector has 8,000 numbers: 4 layers, each with 1,000 numbers for $$h$$ and 1,000 for $$c$$. The decoder sees only that vector. Everything about the source sentence must fit into it.
>
> The idea is strong because it is general. It does not need rules about grammar or word order. Any task where a sequence goes in and a sequence comes out can use it: translation, summaries, answers to questions. This shape, an encoder and a decoder, is exactly the shape that the Transformer keeps.
>
> Note the phrase "a fixed dimensionality". It is the strength of the design, and it is also its weak point.

> [!PAPER] Sutskever et al. (2014) · Figure 1
> [![Figure 1 of the seq2seq paper: a chain of boxes reads A, B, C, then writes W, X, Y, Z, each output fed back as the next input](/img/papers/transformer/pb-s2s-figure1.png)](/img/papers/transformer/pb-s2s-figure1.png)
>
> **What it says:** The model reads "ABC" and writes "WXYZ", and "the LSTM reads the input sentence in reverse, because doing so introduces many short term dependencies".
>
> **What it means:**
>
> Follow the boxes from left to right. The first three boxes read A, B and C, and they write nothing. Then the special token `<EOS>` (end of sentence) tells the model to start writing. It writes W. Then W goes back in as the next input, and the model writes X, and so on. The model stops when it writes `<EOS>`.
>
> The trick of reading in reverse tells us a lot. If you read "A B C" backwards, A is the last word that the encoder sees, and W is the first word that the decoder writes. In translation, the first source word often matches the first target word. Now they are only one step apart, not three. The authors found that this short distance made training much better. So the distance between two related words was already the problem in 2014.

**The equation of the decoder.** How does a model "write" a sentence? It gives a probability to each possible next word, given the words that it wrote before. The probability of the whole sentence is the product of these steps.

> [!PAPER] Bahdanau et al. (2015) · §2.1
> [![Equations 2 and 3 of the Bahdanau paper: the probability of a translation is a product of the probabilities of each next word](/img/papers/transformer/pb-bah-decoder.png)](/img/papers/transformer/pb-bah-decoder.png)
>
> **What it says:** The decoder is trained to "predict the next word" $$y_{t'}$$ from the vector $$c$$ and all earlier words, so it splits the probability of the translation into "ordered conditionals": $$p(\mathbf{y}) = \prod_t p(y_t \mid y_1, \dots, y_{t-1}, c)$$.
>
> **What it means:**
>
> Translation becomes a chain of small guesses. Read the equation as a game. The model sees $$c$$ and writes the first word, with some probability. Then it sees $$c$$ and the first word, and it writes the second word. The symbol $$\prod$$ multiplies the probabilities of all the steps.
>
> Take "le chat noir". Suppose the model gives "le" a probability of 0.9, then "chat" 0.7, then "noir" 0.6. The probability of these three words is $$0.9 \times 0.7 \times 0.6 = 0.378$$. Training makes $$-\log$$ of this number small. Here $$-\log 0.378 = 0.97$$, which is the sum of $$-\log$$ of the three steps. To end the sentence, the model must also predict the end token, which adds one more factor.
>
> The same kind of loss trains the GPT models and the Transformer's decoder, which [softens the target a little](tr-dropout-and-label-smoothing.md). What changes between the models is *how* each step computes its probability, not this equation.

{{FIG:skb_s2s|In short: the encoder reads three words and leaves one note of a fixed size. The decoder writes from that note alone, and each word that it writes goes back in.}}

### Sequence to sequence in code

To see the whole machine work, we need a task that a laptop can learn in half a minute. Ours is to reverse a list of digits: "3 1 4" goes in, and "4 1 3" must come out. It looks easy, but it has the hard part of translation. The decoder must write the first output before it has seen anything except the encoder's summary, and the first output is the *last* input.

The vocabulary has 12 tokens: the digits 0 to 9, a start token (10) and an end token (11). We trained a small model with the library's `nn.LSTM` for 2,500 steps. Then we wrote the two loops of Sutskever et al. by hand, with [our `lstm_cell`](background-the-road-to-the-transformer.md#the-lstm-cell-in-code) and the trained weights:

```python
def greedy_ours(model, src, max_len=30):
    """Method 1: encoder and decoder loops written out, with our lstm_cell and the model's weights."""
    Wi, Wh, bb = model.enc.weight_ih_l0, model.enc.weight_hh_l0, model.enc.bias_ih_l0 + model.enc.bias_hh_l0
    h = c = torch.zeros(1, model.H)
    for t in range(src.shape[1]):                       # the encoder: one digit per step, in order
        h, c, _ = lstm_cell(model.emb(src[:, t]), h, c, Wi, Wh, bb)
    Di, Dh, db = model.dec.weight_ih, model.dec.weight_hh, model.dec.bias_ih + model.dec.bias_hh
    y, out = torch.tensor([BOS]), []
    for _ in range(max_len):                            # the decoder: write, then feed the word back in
        h, c, _ = lstm_cell(model.emb(y), h, c, Di, Dh, db)
        y = (h @ model.out.weight.T + model.out.bias).argmax(-1)     # the most likely next token
        if y.item() == EOS:
            break
        out.append(y.item())
    return out, h
```

Read it as two loops. The first loop is the encoder. It reads one digit per step, and it throws away every state except the last pair `h, c`. That pair plays the role of the one fixed vector of the 2014 paper: here, 64 + 64 numbers. (Careful with the letter: `c` in the code is the memory cell of the LSTM, and $$c$$ in the equation is the whole note.)

The second loop is the decoder. It starts from that pair and the start token. At each step, it turns `h` into 12 scores, picks the best token with `argmax`, and feeds that token back in as the next input. It stops when it writes the end token.

> [!DEFINITION] Greedy decoding
> Writing an output by taking the single most likely token at each step and never going back. It is the fastest way to decode. **Beam search**, which the Transformer paper uses, keeps several candidate sentences at each step and picks the best complete one.

Method 2 is the same loop with the library's layers: `nn.LSTM` reads the whole input in one call, and `nn.LSTMCell` takes the decoder steps.

```python
def greedy_lib(model, src, max_len=30):
    """Method 2: the same loop with nn.LSTM for the encoder and nn.LSTMCell for the decoder."""
    _, (h, c) = model.enc(model.emb(src))
    h, c = h[0], c[0]
    y, out = torch.tensor([BOS]), []
    for _ in range(max_len):
        h, c = model.dec(model.emb(y), (h, c))
        y = model.out(h).argmax(-1)
        if y.item() == EOS:
            break
        out.append(y.item())
    return out, h
```

```text
== 5. A tiny sequence-to-sequence model: reverse a list of digits
  encoder LSTM 16 -> 64, decoder LSTM cell 16 -> 64, output 64 -> 12; 42,956 weights
  trained 2,500 steps of 64 lists, lengths 3 to 12, teacher forcing; last loss 0.004; 29 s on the CPU
  input  [3, 1, 4, 1, 5, 9, 2, 6]
  ours   [6, 2, 9, 5, 1, 4, 1, 3]
  nn.LSTM / nn.LSTMCell [6, 2, 9, 5, 1, 4, 1, 3]; same tokens: True; max |h ours - h library| 6.6e-07
```

The model reversed the 8 digits correctly, and both versions wrote the same tokens. Their last states differ by less than one millionth, which is rounding in 32-bit numbers. Note one fact about `nn.LSTM`: it reads the whole input in one call, but inside it still takes the 8 steps in order. A faster library does not remove the chain.

During training, we did not use these loops for the decoder. We gave it the correct earlier digits at each step, not its own guesses. This is called **teacher forcing**, and [a later page](tr-teacher-forcing-and-writing.md) shows why it matters so much for the Transformer.

## The bottleneck: one vector for the whole sentence

> [!PAPER] Bahdanau et al. (2015) · §1
> [![The paragraph that names the problem: all the information of the source sentence must be compressed into one fixed-length vector](/img/papers/transformer/pb-bah-issue.png)](/img/papers/transformer/pb-bah-issue.png)
>
> **What it says:** The network must "compress all the necessary information of a source sentence into a fixed-length vector". The authors report earlier measurements that the performance of a basic encoder-decoder "deteriorates rapidly as the length of an input sentence increases".
>
> **What it means:**
>
> Imagine that you must translate a long paragraph, but you can read it only once. Then you must close the book and write the translation from a note of 30 words. For a short sentence, the note is enough. For a long sentence, you forget details, and the translation gets worse.
>
> This is the fixed-length vector. It has the same size for a sentence of 5 words and a sentence of 50 words. A longer sentence has more information, but the vector cannot grow. The authors suspected that this hurts long sentences, and their measurements fit the idea. It is not a law. Sutskever's large model, with 8,000 numbers and the reversed input, lost little on long sentences.

We measured this drop on the digit task too. The same small model got every list of 4 digits right, but only 19.2% of the lists of 12 digits. Its note has $$64 + 64 = 128$$ numbers, for 4 digits and for 12. In principle, 128 numbers could hold 12 digits, which are only about 40 bits. But this small model did not learn to pack them in our training. [The next page](tr-the-first-attention.md#the-same-drop-on-our-digit-task) shows the full table, next to the repair.

> [!TIP] Try it yourself
> A model gives the three words of a translation the probabilities 0.5, 0.8 and 0.5. What is the probability of these three words, and what is their loss?
>
> <details><summary>Show the answer</summary>
>
> The product is $$0.5 \times 0.8 \times 0.5 = 0.2$$. The loss is $$-\log 0.2 = 1.61$$. You also get it as the sum $$0.69 + 0.22 + 0.69 = 1.60$$; the small difference is rounding.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **The encoder reads, the decoder writes.** Each is an LSTM, and the decoder starts from the last state of the encoder.
> - **A sentence is a chain of small guesses.** Its probability is the product of the probabilities of its words, and training makes the sum of $$-\log$$ small.
> - **Everything passes through one vector of a fixed size.** It does not grow with the sentence, so long sentences are harder.
> - **The Transformer keeps this shape,** an encoder and a decoder, and it keeps the loss. It removes the single vector.

## Check yourself

<details><summary>When does the decoder stop?</summary>

When it writes the end token, `<EOS>`. Nobody tells it the length in advance.

</details>

<details><summary>Why did it help to read the source sentence in reverse?</summary>

The first source word often matches the first target word. In reverse order they are close together, so the signal has a short way to travel.

</details>

<details><summary>Is a bigger vector a full repair?</summary>

It helps, but its size is still fixed while sentences grow, and the model must learn to pack and unpack it. Attention keeps one vector for each word instead.

</details>

**Next:** the decoder may [look back at every word](tr-the-first-attention.md), and the note is no longer the only thing it has.

## The paper and the code

`tx_partb_scratch.py` trains the digit model and holds both versions of the loop.

[Sutskever et al. 2014](https://arxiv.org/abs/1409.3215) · [Bahdanau et al. 2015](https://arxiv.org/abs/1409.0473) · [Paper (arXiv 1706.03762)](https://arxiv.org/abs/1706.03762) · [Our code for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

<!--PAGE
slug: tr-the-first-attention
title: "Attention: Look Back at Every Word"
description: "The idea of 2015 that the Transformer is built on: score every source word, turn the scores into weights, and mix. By hand, in code, and on a task where the older model struggles."
covers: "Bahdanau et al. 2015; Luong et al. 2015, §3.1"
-->

You translate "the black cat" into French and you are about to write "noir". You do not recite the whole English sentence in your head. You glance back at one word: "black".

This page shows how a network learns that glance. The older design gave the writer only [one fixed vector for the whole sentence](tr-encoder-decoder-and-the-bottleneck.md). Now it keeps one vector for every source word, and it chooses what to read each time it writes a word. This is **attention**, and the three steps on this page are the heart of the Transformer.

## Attention: look back at every word

> [!PAPER] Bahdanau et al. (2015) · Abstract
> [![The abstract of the Bahdanau paper: the fixed-length vector is a bottleneck, so the model searches the source sentence for the relevant parts](/img/papers/transformer/pb-bah-abstract.png)](/img/papers/transformer/pb-bah-abstract.png)
>
> **What it says:** "The use of a fixed-length vector is a bottleneck", so the model learns to "(soft-)search for parts of a source sentence that are relevant to predicting a target word".
>
> **What it means:**
>
> The fix is to keep the book open. The encoder no longer gives one vector. It keeps one vector for each source word, called an **annotation** $$h_j$$. When the decoder writes a word, it looks back at all of the annotations and picks the ones that it needs now.
>
> "Soft" is the important word. A hard search would pick exactly one source word. A soft search gives each source word a weight between 0 and 1, and the weights add up to 1. Then it takes the weighted mix. A soft choice has a gradient, so the network can learn where to look with normal backpropagation.

{{FIG:pb_bottleneck|Top: in sequence to sequence, every input word must pass through one vector c of a fixed size. Bottom: with attention, the decoder keeps all the input vectors and makes a new mix of them for each word that it writes. The weights are the real numbers from the small example on this page.}}

**The equation of attention.** This is the most important equation on this page, because [the attention of the Transformer](part-3-attention.md) builds on it directly.

> [!PAPER] Bahdanau et al. (2015) · §3.1
> [![Equations 5 and 6: the context vector is a weighted sum of annotations, and the weights are a softmax of alignment scores](/img/papers/transformer/pb-bah-context.png)](/img/papers/transformer/pb-bah-context.png)
>
> **What it says:** The context vector $$c_i$$ is "a weighted sum of these annotations", $$c_i = \sum_j \alpha_{ij} h_j$$. The weights are a softmax of scores $$e_{ij} = a(s_{i-1}, h_j)$$, where $$a$$ is an "alignment model which scores how well the inputs around position j and the output at position i match".
>
> **What it means:**
>
> There are three steps, and they are the same three steps in the Transformer. First, **score**: for each source word $$j$$, compute a number $$e_{ij}$$ that says how well it fits what the decoder needs now. The decoder's need is its state $$s_{i-1}$$. Second, **normalize**: the softmax changes the scores into weights that are positive and add up to 1. Third, **mix**: add the annotations, each one multiplied by its weight.
>
> In this paper, the score $$a$$ is a small neural network: $$e_{ij} = v^\top \tanh(W s_{i-1} + U h_j)$$. It is trained together with the rest of the model. The Transformer keeps steps two and three exactly. It changes step one to a dot product, the score that we use next.
>
> Note what is new. The context vector now has an index $$i$$. Each output word gets its own context, made for that word. The old model had one $$c$$ for all output words.

Here is the calculation by hand, with the dot product as the score so that you can check it. A **dot product** multiplies two vectors entry by entry and adds the results: $$[-1, 2] \cdot [1, 1] = -1 + 2 = 1$$. It is large when the two vectors point the same way. The source "the black cat" has three annotations of 2 numbers: $$h_1 = [1, 0]$$, $$h_2 = [0, 1]$$, $$h_3 = [1, 1]$$. The decoder is about to write "noir", and its state is $$s = [-1, 2]$$.

$$
e = [s \cdot h_1,\ s \cdot h_2,\ s \cdot h_3] = [-1,\ 2,\ 1]
$$

$$
\alpha = \text{softmax}(e) = \frac{[e^{-1},\ e^{2},\ e^{1}]}{e^{-1} + e^{2} + e^{1}} = \frac{[0.37,\ 7.39,\ 2.72]}{10.48} = [0.035,\ 0.705,\ 0.259]
$$

$$
c = 0.035 \cdot [1, 0] + 0.705 \cdot [0, 1] + 0.259 \cdot [1, 1] = [0.295,\ 0.965]
$$

(We round only at the end. With the rounded weights on this line you would get 0.294 and 0.964.)

The word "black" gets 71% of the weight, which is what the decoder needs to write "noir". The word "the" gets only 3.5%. Our script printed the same three results. The decoder then uses this mix, together with its state, to give a probability to each possible next word.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tf_look"></div><figcaption>The same three source words, read in two ways. With one vector, everything passes through one small note. With attention, the decoder reads all three, and a thicker line means more weight. Press a button to change the way, and drag to turn the picture.</figcaption></figure>

### Bahdanau's score in code

The hand calculation used the dot product as the score, to keep the numbers small. Bahdanau's own score is the small network $$e_j = v^\top \tanh(W s + U h_j)$$. We write it two ways on the same example. **Method 1** follows the equations one source word at a time. **Method 2** computes all the words at once with matrix products and `torch.softmax`, which is how real code does it.

```python
H = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])   # annotations of "the", "black", "cat": (3, 2)
s = torch.tensor([-1.0, 2.0])                             # decoder state before "noir": (2,)
Wa = torch.tensor([[1.0, 0.0], [0.0, 1.0]])               # small weights we chose by hand, so you can check
Ua = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
va = torch.tensor([-1.0, 1.0])


def additive_attention_loop(s, H, Wa, Ua, va):
    """Method 1: one source word at a time, exactly as the equations read."""
    e = []
    for h_j in H:                                          # j = 1, 2, 3
        e.append(va @ torch.tanh(Wa @ s + Ua @ h_j))      # a small network gives one score per word
    e = torch.stack(e)                                     # (3,)
    alpha = torch.exp(e) / torch.exp(e).sum()              # softmax: positive, adds up to 1
    c = sum(alpha[j] * H[j] for j in range(len(H)))        # weighted sum of the annotations
    return e, alpha, c


def additive_attention_batched(s, H, Wa, Ua, va):
    """Method 2: the same maths for all words at once, with torch's softmax and a matrix product."""
    e = torch.tanh(s @ Wa.T + H @ Ua.T) @ va               # (3, 2) -> (3,): all scores in one line
    alpha = torch.softmax(e, dim=0)
    return e, alpha, alpha @ H                             # (3,) @ (3, 2) -> (2,)
```

In a trained model, $$W$$, $$U$$ and $$v$$ are learned. Here we chose them by hand, so that you can follow every number: $$W$$ and $$U$$ are the identity matrix, and $$v = [-1, 1]$$. The three steps are the three lines of Method 1: score, softmax, weighted sum.

```text
== 4. Additive attention (Bahdanau): e_j = v . tanh(W s + U h_j), on the page example
  W s = [-1.0, 2.0]; U h_j = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
  tanh(W s + U h_j) = [[0.0, 0.964], [-0.762, 0.995], [0.0, 0.995]]
  scores e = [0.964, 1.757, 0.995]   weights alpha = [0.236, 0.521, 0.243]   context c = [0.479, 0.764]
  batched torch: e = [0.964, 1.757, 0.995]   alpha = [0.236, 0.521, 0.243]   c = [0.479, 0.764]   max difference 0.0e+00
  dot score for comparison: e = [-1.0, 2.0, 1.0]  alpha = [0.035, 0.705, 0.259]  c = [0.295, 0.965]; F.scaled_dot_product_attention (scale 1) c = [0.295, 0.965]
```

Check the score of "black" by hand. $$W s + U h_2 = [-1, 2] + [0, 1] = [-1, 3]$$, and $$\tanh$$ gives $$[-0.762, 0.995]$$. Then $$v^\top$$ of that is $$0.762 + 0.995 = 1.757$$. The loop and the batched version agree exactly.

"Black" again gets the largest weight, 52%. The dot score gave it 71%. That is an effect of our small hand-made weights, not a rule: with $$v = [-3, 3]$$ in place of $$[-1, 1]$$, the additive score gives "black" 84%.

The last line runs the dot score through PyTorch's `F.scaled_dot_product_attention`, the function that modern Transformer code calls. With the scale set to 1, it gives our hand result, $$[0.295, 0.965]$$. The Transformer's attention is this function, with a scale that [another page](tr-why-divide-by-the-square-root.md) explains.

A learner often mixes up the two kinds of score. The additive score needs a small network for every pair of decoder state and source word. The dot score needs one dot product for each pair, and all pairs together form one matrix product. In practice that is much faster, and the Transformer paper gives this as its reason to choose the dot product.

> [!PAPER] Bahdanau et al. (2015) · §3.1
> [![The paragraph that names the idea: this implements a mechanism of attention in the decoder](/img/papers/transformer/pb-bah-attention.png)](/img/papers/transformer/pb-bah-attention.png)
>
> **What it says:** "Intuitively, this implements a mechanism of attention in the decoder", and it will "relieve the encoder from the burden of having to encode all information" into a fixed-length vector.
>
> **What it means:**
>
> This is where the word **attention** enters machine translation. A person who translates does the same. To write a French word, they look back at the one or two English words that it comes from. They do not keep the whole sentence in their head at once.
>
> The burden moves. Before, the encoder had to pack everything into one vector before the decoder began. Now the encoder only has to describe each word well, in its place. The decoder fetches what it needs, when it needs it.

> [!PAPER] Bahdanau et al. (2015) · Figure 2
> [![Figure 2: BLEU score against sentence length. The attention models stay flat while the plain encoder-decoder models fall as sentences get longer](/img/papers/transformer/pb-bah-figure2.png)](/img/papers/transformer/pb-bah-figure2.png)
>
> **What it says:** The figure shows the BLEU scores of the translations "with respect to the lengths of the sentences".
>
> **What it means:**
>
> BLEU is a score from 0 to 100 that counts how many word groups of a translation also appear in a human translation. Higher is better. The x-axis is the length of the source sentence. "RNNenc" is the old model with one vector, and "RNNsearch" is the model with attention. The number 30 or 50 is the longest sentence in training.
>
> The two old curves fall after about 20 words. RNNenc-30 drops from about 21 to about 2 at 60 words. RNNsearch-50 stays near 26 to 27 from about 15 words up to 60. RNNsearch-30 also falls on sentences much longer than those in its training, but it stays above the old model. This picture is strong evidence that the fixed vector was a bottleneck, and that attention helps.

### The same drop on our digit task

We can make a small version of Figure 2 ourselves. We took the [digit-reversing model](tr-encoder-decoder-and-the-bottleneck.md#sequence-to-sequence-in-code), which reads a list of digits and writes it backwards, and trained a second copy with Bahdanau attention added. The new part is one method of the model. It scores every annotation against the decoder state, takes the softmax, and mixes:

```python
    def context(self, s, ann):                          # s (B, H), ann (B, n, H)
        e = self.va(torch.tanh(self.Wa(s).unsqueeze(1) + self.Ua(ann))).squeeze(-1)   # (B, n)
        alpha = torch.softmax(e, -1)
        return (alpha.unsqueeze(-1) * ann).sum(1), alpha                               # (B, H)
```

This is our `additive_attention_batched`, for a whole batch `B` and $$n$$ source digits. `ann` holds one annotation per input digit, the encoder state after each step, with the shape (B, n, 64). Both models had the same training plan: 2,500 steps, random lists of 3 to 12 digits. Then we tested each one on 500 random lists of each length. There are only 10,000 different lists of 4 digits, so many of those had also come up in training:

```text
== 6. The bottleneck: exact-match accuracy on 500 new lists of each length
  same model plus additive attention: 68,364 weights; last loss 0.001; 36 s
  length   no attention   with attention   (whole list right; tokens right)
       4  100.0% (100.0%)   100.0% (100.0%)
       8   95.4% (99.5%)   100.0% (100.0%)
      12   19.2% (89.3%)    97.4% (99.8%)
      16    0.4% (72.7%)    23.4% (91.3%)   longer than any training list
```

The first number in each cell is the share of lists where every digit is right. The number in brackets is the share of single tokens that are right, where the end token counts too. Without attention, the model is perfect at 4 digits and falls to 19.2% at 12 digits. It did not learn to keep 12 digits in order in its 64 + 64 numbers. With attention, it gets 97.4% at 12 digits, because at each step it can look straight at the digit that it needs. It also has more weights, 68,364 against 42,956, so this is not a perfectly equal contest.

At 16 digits, longer than any list in training, both models fail more often. But attention still gets 91.3% of the single tokens right, against 72.7%. This is a toy, and the test gives the decoder the correct earlier digits (teacher forcing), so it measures each step, not free writing. But it shows the same shape as Figure 2: the plain model drops with length, and attention keeps it up.

> [!PAPER] Bahdanau et al. (2015) · Figure 3
> [![Figure 3: four grids of attention weights between English and French words. The bright cells mostly follow the diagonal, with a reversed block where word order changes](/img/papers/transformer/pb-bah-figure3.png)](/img/papers/transformer/pb-bah-figure3.png)
>
> **What it says:** "Each pixel shows the weight $$\alpha_{ij}$$" of source word $$j$$ for target word $$i$$, from black (0) to white (1).
>
> **What it means:**
>
> Each grid is the attention of one sentence. The columns are English words, and the rows are the French words that the model wrote. A white cell means "to write this French word, the model looked at this English word".
>
> Most bright cells are on the diagonal, because English and French often keep the same order. Now look at grid (a). "European Economic Area" becomes "zone économique européenne", in the reverse order. The bright cells make a small reversed diagonal there. Nobody told the model about word order: it learned where to look from the translations alone. The Transformer paper shows [the same kind of picture](tr-inside-the-heads.md) in its appendix.

## Dot-product attention

Later in 2015, Luong, Pham and Manning tried several score functions. Their results pointed toward the one that the Transformer uses.

> [!PAPER] Luong et al. (2015) · §3.1
> [![Equation 7 of Luong et al.: the alignment vector is a softmax of scores between the current target state and every source state](/img/papers/transformer/pb-luong-score.png)](/img/papers/transformer/pb-luong-score.png)
> [![The three score functions of Luong et al.: dot, general and concat](/img/papers/transformer/pb-luong-score2.png)](/img/papers/transformer/pb-luong-score2.png)
>
> **What it says:** A "global" model will "consider all the hidden states of the encoder", and the score is a "content-based function" with three forms: $$h_t^\top \bar{h}_s$$ (dot), $$h_t^\top W_a \bar{h}_s$$ (general) and $$v_a^\top \tanh(W_a[h_t; \bar{h}_s])$$ (concat).
>
> **What it means:**
>
> The softmax and the weighted sum are the same as in Bahdanau et al. The score changes. So does its place in the decoder: Luong scores with the current state, and Bahdanau with the state before it. "Concat" is close to Bahdanau's small network. "Dot" is the most basic one: multiply the two vectors entry by entry and add. Two vectors that point the same way get a large score.
>
> The dot product has a big practical advantage. To score one decoder state against all $$n$$ source states, you do one multiplication of a vector by a matrix. To score all decoder states against all source states, you do one multiplication of two matrices. Graphics cards are made for exactly this operation. The Transformer's [scaled dot-product attention](part-3-attention.md) is close to the "general" form, with learned matrices on both sides and one more scale factor.

> [!TIP] Try it yourself
> The decoder state is now $$s = [2, 0]$$, and the three annotations stay $$[1, 0]$$, $$[0, 1]$$ and $$[1, 1]$$. Compute the scores, the weights and the mix.
>
> <details><summary>Show the answer</summary>
>
> The scores are $$[2, 0, 2]$$. Then $$e^2 = 7.39$$ and $$e^0 = 1$$, with the sum $$15.78$$. The weights are $$[0.468, 0.063, 0.468]$$. The mix is $$[0.937, 0.532]$$, if you round only at the end.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Attention has three steps:** score each source word, turn the scores into weights with a softmax, and take the weighted sum.
> - **Each output word gets its own mix.** In our example, "black" got 71% of the weight for "noir".
> - **The bottleneck is measurable.** On our digit task, the model without attention got 19.2% of the 12-digit lists right. With attention it was 97.4%.
> - **A dot-product score** turns attention into products of matrices, which graphics cards do very fast.

## Check yourself

<details><summary>Why is the search "soft" and not a hard choice of one word?</summary>

A weighted mix has a gradient, so normal training can teach the model where to look. A hard choice of one word has none.

</details>

<details><summary>What changes between Bahdanau's attention and the dot-product form?</summary>

Mainly the score. The softmax and the weighted sum stay the same. In Luong's version, the decoder also uses its current state and not the one before.

</details>

<details><summary>At 16 digits both models fail more often. Why is that not a failure of the idea?</summary>

No training list was longer than 12 digits. Attention still gets more single tokens right, 91.3% against 72.7%.

</details>

**Next:** attention repaired the memory, but [the models still read one word at a time](tr-the-price-of-one-step-at-a-time.md).

## The paper and the code

`tx_partb_scratch.py` holds both scores and the digit models.

[Bahdanau et al. 2015](https://arxiv.org/abs/1409.0473) · [Luong et al. 2015](https://arxiv.org/abs/1508.04025) · [Paper (arXiv 1706.03762)](https://arxiv.org/abs/1706.03762) · [Our code for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

<!--PAGE
slug: tr-the-price-of-one-step-at-a-time
title: "The Price of One Step at a Time"
description: "Six days on 96 GPUs: what it cost to read a sentence word by word, a small timing of our own, and the list of ideas that the Transformer keeps or drops."
covers: "Wu et al. 2016, §8.3; Gehring et al. 2017, Abstract"
-->

Give a hundred cooks a hundred potatoes to peel, and the job takes a minute. Give them one recipe where each step needs the step before, and ninety-nine of them stand and wait.

In 2016, the best translation systems were such a recipe. They were stacks of LSTMs, networks that read a sentence one word after the other, with [attention](tr-the-first-attention.md) on top. This page asks what that waiting cost, and which of the older ideas the Transformer could keep.

## The price of one step at a time

By 2016, the best translation systems were large stacks of LSTMs with attention. They were good, but they were slow to train. The reason is the chain in $$h_t = f(x_t, h_{t-1})$$. Here $$h_t$$ is the note that the network keeps after word $$t$$, and $$x_t$$ is the word itself. So step $$t$$ must wait for step $$t-1$$.

> [!PAPER] Wu et al. (2016), GNMT · §8.3
> [![A line from the GNMT paper: it takes around 6 days to train a basic model using 96 NVIDIA K80 GPUs](/img/papers/transformer/pb-gnmt-time.png)](/img/papers/transformer/pb-gnmt-time.png)
>
> **What it says:** "On WMT En→Fr, it takes around 6 days to train a basic model using 96 NVIDIA K80 GPUs."
>
> **What it means:**
>
> GNMT was Google's production translation system in 2016. It had 8 LSTM layers in the encoder and 8 in the decoder, with attention between them. To train it on English to French took almost a week on 96 GPUs, the chips of graphics cards.
>
> A graphics card has thousands of small calculators that work at the same time. It is fast when it can give many independent calculations to them. An RNN gives it one step, waits, then gives it the next step. The batch of sentences runs in parallel, but the words inside each sentence do not. The GNMT paper describes many tricks to win back some parallel work, such as putting each layer on its own card.

The sentence does not say how much computing that is. Multiply it out: $$96 \times 6 = 576$$ GPU-days. That is about a year and seven months of work for one GPU, if the work could be split perfectly.

We measured the same effect on a laptop CPU. One LSTM layer and one self-attention layer, both with $$d = 512$$, read a batch of 32 sequences of $$n$$ tokens. The LSTM must take $$n$$ steps in a row. Self-attention compares all the tokens in one step.

<figure><img src="/img/papers/transformer/partb-run.png" alt="Terminal output of tx_partb.py: one RNN step by hand, the size of the gradient over 1 to 50 steps for a tanh RNN and two LSTMs, the attention example by hand, and the time of an LSTM and a self-attention layer for 16, 64 and 256 tokens" loading="lazy" /><figcaption>The full output of tx_partb.py, as it ran for this article.</figcaption></figure>

For 256 tokens, the LSTM step loop took 121.6 ms, the built-in `nn.LSTM` took 99.1 ms, and the self-attention layer took 33.0 ms. Both times grow with $$n$$. But the LSTM grows because it needs more steps in a row, and more calculators cannot shorten a chain. Self-attention grows because it does more work in each step, and more hardware does help. We also ran [a test on a laptop GPU](tr-one-word-at-a-time.md#real-layers-on-a-laptop-gpu). It uses another recurrent layer and another way to take the time, so the two tests cannot be compared directly.

What this run cannot show: these are untrained layers, with no decoder and no training step, on a CPU. It measures one forward pass only. It does not reproduce any number from the papers. Two other pages do the full count behind Table 1 of the Transformer paper: [the work](part-4-why-self-attention.md), and [the waiting steps and paths](tr-waiting-steps-and-paths.md).

> [!PAPER] Gehring et al. (2017), ConvS2S · Abstract
> [![The abstract of the ConvS2S paper: an architecture based entirely on convolutions, where computations over all elements can be fully parallelized](/img/papers/transformer/pb-conv-abstract.png)](/img/papers/transformer/pb-conv-abstract.png)
>
> **What it says:** "Compared to recurrent models, computations over all elements can be fully parallelized during training", and "the number of non-linearities is fixed and independent of the input length".
>
> **What it means:**
>
> In May 2017, one month before the Transformer, a team at Facebook removed the recurrence. Their model uses **convolutions**: each layer looks at a small window of neighbour tokens, for example 3 words. All windows of a layer can be computed at the same time, so training is fast. They kept attention between the encoder and the decoder, now with a dot-product score and in every layer of the decoder.
>
> The second phrase is about the vanishing gradient. In an RNN, the path from the first word to the last word passes through $$n$$ steps, so it gets longer with the sentence. In ConvS2S, the path has a fixed number of layers. But there is a cost: a window of 3 words means that two words far apart need many layers to meet. The Transformer's answer is to let every word look at every other word in one layer.

## What the Transformer keeps, and what it drops

Now you can read the Transformer paper as an answer. It keeps the **encoder and decoder** of sequence to sequence, and the **next-word loss** of the decoder. It keeps **attention** from the 2015 paper, with a dot-product score, which Luong's paper also tested. And it keeps the goal of ConvS2S: **all positions at once** in training.

It drops the recurrence completely. (When it writes, its decoder still gives one word at a time.) No equation inside its layers needs the state of the word before. Inside one sentence, words find each other with attention too. Each word of the input attends to the other words of the input, and this is **self-attention**. [Earlier models had used it too](tr-the-models-that-came-closest.md). New is that it takes the place of the recurrence.

{{FIG:skb_keep|In short: the ideas of the older models that stay in the Transformer, the ones that go, and the one that takes their place.}}

> [!TIP] Try it yourself
> A layer with centred windows of 3 words (one on each side) connects neighbours only. Two such layers connect words that are 2 places apart. How many layers connect two words that are 10 places apart?
>
> <details><summary>Show the answer</summary>
>
> Each layer moves information by 1 place to each side, so it takes 10 layers. Self-attention needs 1.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **The quality was good, the speed was not.** GNMT needed about 6 days on 96 GPUs for one basic model.
> - **A chain cannot be split.** More calculators help with much work at the same time. They do not help when each step waits for the one before.
> - **In our test with 256 tokens,** an LSTM layer took 99.1 ms and a self-attention layer 33.0 ms on a laptop CPU.
> - **The Transformer keeps** the encoder and decoder, the next-word loss and attention. It drops the recurrence.

## Check yourself

<details><summary>Why does the time of both layers grow with the length, but for different reasons?</summary>

The LSTM needs more steps in a row. Self-attention needs more work in each step, and that work can be shared between many calculators.

</details>

<details><summary>What is self-attention?</summary>

Attention inside one sentence: each word looks at the other words of the same sentence.

</details>

<details><summary>ConvS2S had already removed the recurrence. What was left to improve?</summary>

Its windows are small, so two words far apart need many layers to meet.

</details>

**Next:** the paper makes its claim in one sentence: [attention is all you need](part-1-the-big-idea.md).

## The paper and the code

`tx_partb.py` does the timing.

[Wu et al. 2016](https://arxiv.org/abs/1609.08144) · [Gehring et al. 2017](https://arxiv.org/abs/1705.03122) · [Paper (arXiv 1706.03762)](https://arxiv.org/abs/1706.03762) · [Our code for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)
