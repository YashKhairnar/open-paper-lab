---
title: "Rotary Position Embedding (RoPE)"
summary: "Why attention needs position, why absolute position embeddings mix position into content, and how RoPE turns relative distance into 2D rotation."
description: "Why attention needs position, why absolute position embeddings mix position into content, and how RoPE turns relative distance into 2D rotation."
math: true
---

<link rel="stylesheet" href="{{ '/assets/notes/rope/rope-visuals.css' | relative_url }}" />
<script src="{{ '/assets/notes/rope/rope-visuals.js' | relative_url }}" defer></script>

_Su et al., 2021 (RoFormer)._ These notes build Rotary Position Embedding (RoPE) from the ground up around one running example sentence: **"I love cats"**. We start with why attention loses word order, why adding a position vector at the input entangles position with content, and how rotating queries and keys by a position-dependent angle makes attention scores depend only on relative distance. [Read the RoFormer paper](https://arxiv.org/abs/2104.09864)

## Attention scores and why order disappears

Take three words at positions 0, 1, and 2:

| Position | 0 | 1 | 2 |
| --- | --- | --- | --- |
| Sentence | I | love | cats |

In a Transformer's self-attention layer, every word produces three vectors of per-head width $$d_{\text{head}}$$<span class="rope-info"><button type="button" class="rope-info-btn" aria-label="What is d_head?">i</button><span class="rope-info-tip" role="tooltip"><strong>Per-head dimension (<em>d</em><sub>head</sub>):</strong> Multi-head attention splits a token's full vector (width <em>d</em><sub>model</sub>) across <em>h</em> heads, so each head's <em>q</em>, <em>k</em>, and <em>v</em> have width <em>d</em><sub>head</sub> = <em>d</em><sub>model</sub> / <em>h</em> (often 64 or 128). RoPE rotates <em>q</em> and <em>k</em> inside each head separately.</span></span>: a **query** $$q$$ ("what am I looking for?"), a **key** $$k$$ ("what do I offer?"), and a **value** $$v$$ ("what content do I pass forward?").

Look at **"cats"** attending to **"love"**. The **score** of **"cats"** looking at **"love"** is the dot product $$q_{\text{cats}} \cdot k_{\text{love}} = q_{\text{cats}}^\top k_{\text{love}}$$, a single number measuring how strongly **"cats"** attends to **"love"** (before dividing by $$\sqrt{d_{\text{head}}}$$). **"cats"** takes its own $$q_{\text{cats}}$$ and dots it with the $$k$$ of every word in the sentence (**"I"**, **"love"**, and itself), producing three scores. Applying softmax turns those three scores into three non-negative weights that add up to 1—a weighted average whose weights sum to one. Multiplying each word's $$v$$ by its weight and summing gives the attention output for **"cats"** in that layer. Throughout these notes, **score** always means this raw dot product $$q \cdot k$$.

Without a position encoding, $$q$$ and $$k$$ are computed from each word's embedding vector alone (in deeper layers they also mix in other words' content). Nothing in that calculation depends on where a word sits in the sequence. If you shuffle **"I love cats"** into **"cats love I"**, every pair of words gets the exact same score as before—the same computation follows each token when rows are reordered (*permutation equivariant*). Because the weights and outputs just permute along with the words, the model cannot tell **"I love cats"** apart from **"cats love I"**. To fix this, we have to tell the model where each word sits. Any method that injects token order into the network is a **position encoding**.

## The problem with absolute position encoding

### How it works: add a vector per position
{: data-toc-skip=""}

When the original Transformer ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)) and GPT-2 were introduced, they used **absolute position encoding** (absolute PE). You prepare a vector $$p_t \in \mathbb{R}^{d_{\text{model}}}$$ for each position $$t$$, matching the width of a word embedding, and add it to the word embedding once before the first layer:

$$
\text{input}_t = \text{embedding}(\text{word}_t) + p_t.
$$

For **"I love cats"**:

- **"I"** at $$t=0 \;\rightarrow\; \text{embedding}(\text{I}) + p_0$$
- **"love"** at $$t=1 \;\rightarrow\; \text{embedding}(\text{love}) + p_1$$
- **"cats"** at $$t=2 \;\rightarrow\; \text{embedding}(\text{cats}) + p_2$$

Every later layer only sees this already-added vector. The position vectors $$p_t$$ come in two main flavors: the original Transformer computes them from sines and cosines across a geometric bank of frequencies (fixed, not trained), while GPT-2 treats $$p_t$$ as a learned lookup table with one row per position. Either way, $$p_t$$ enters once at the bottom of the stack, so $$q$$, $$k$$, $$v$$, and the MLP layers all carry position mixed into the residual stream.

### Why scores track "which position" instead of "how far apart"
{: data-toc-skip=""}

Now insert one word at the start: **"Oh I love cats"**.

| Position | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| Position vector | $$p_0$$ | $$p_1$$ | $$p_2$$ | $$p_3$$ |
| Sentence 1 | I | love | cats | |
| Sentence 2 | Oh | I | love | cats |

In both sentences, **"love"** sits immediately before **"cats"** (one token to the left). Yet in Sentence 2 both words have shifted right by one slot, so their added position vectors change from $$(p_1, p_2)$$ to $$(p_2, p_3)$$. As a result, the score of **"cats"** looking at **"love"** changes between the two sentences even though their local relationship has not changed at all.

The algebra shows exactly why. Let **"cats"** sit at position $$m$$ with word vector $$x_m$$ and **"love"** sit at position $$n$$ with word vector $$x_n$$, and let $$W_q, W_k$$ be the learned query and key projection matrices. With absolute PE, $$q_m = W_q(x_m + p_m)$$ and $$k_n = W_k(x_n + p_n)$$. Expanding the dot product gives four terms:

$$
\begin{aligned}
q_m^\top k_n &= (x_m + p_m)^\top W_q^\top W_k (x_n + p_n) \\
&= \underbrace{x_m^\top W_q^\top W_k x_n}_{\text{content–content}}
+ \underbrace{x_m^\top W_q^\top W_k p_n}_{\text{content–pos } n} \\
&\quad + \underbrace{p_m^\top W_q^\top W_k x_n}_{\text{pos } m\text{–content}}
+ \underbrace{p_m^\top W_q^\top W_k p_n}_{\text{pos } m\text{–pos } n}.
\end{aligned}
$$

Prepend **"Oh"** and $$m$$ shifts from 2 to 3 while $$n$$ shifts from 1 to 2. Only the first term stays unchanged; the last three terms all change because $$p_m$$ and $$p_n$$ become different vectors. Crucially, the two middle cross-terms each depend on only *one* word's absolute position, so they cannot in general collapse to a function of the offset $$n - m$$ alone.

What we actually want is a built-in notion of **"one position apart"**. With absolute PE, the model has to learn that relationship separately for every pair of positions seen in training—$$(0, 1)$$, $$(1, 2)$$, $$(57, 58)$$, and so on. At positions longer than the training context, it never practiced those specific combinations: a learned position table simply has no row past its maximum length, and even sinusoidal absolute PE tends to degrade sharply when extrapolating past training lengths.

Earlier relative position methods ([Shaw et al., 2018](https://arxiv.org/abs/1803.02155)) fixed this by injecting learned relative-distance embeddings directly into the attention matrix, but modifying the attention score matrix per pair adds memory and kernel overhead and is awkward to combine with linear-attention variants. RoPE achieves relative positioning without touching the attention matrix structure at all.

## RoPE: encoding position as a rotation

What we want is a **relative position encoding**: the attention score between two tokens should depend only on their content and how far apart they are, not on their absolute indices in the sequence.

<figure class="rope-visual">
  <img src="{{ '/assets/notes/rope/abs-vs-rope-ilovecats.svg' | relative_url }}" alt="Comparison of Absolute PE added once at the input versus RoPE rotating queries and keys in every attention layer." loading="lazy">
  <figcaption><strong>Where position enters.</strong> Absolute PE adds <em>p<sub>t</sub></em> to the token embedding once before Layer 1, mixing position into <em>q</em>, <em>k</em>, <em>v</em>, and the MLP. RoPE leaves embeddings and <em>v</em> untouched, and instead rotates <em>q<sub>m</sub></em> and <em>k<sub>n</sub></em> inside each attention layer.</figcaption>
</figure>

### The recipe: multiply $$q$$ and $$k$$ by a position matrix
{: data-toc-skip=""}

In every attention layer, after projecting each token's hidden state into $$q$$ and $$k$$, RoPE multiplies each vector by a fixed (non-learned), position-dependent matrix $$R(t) \in \mathbb{R}^{d_{\text{head}} \times d_{\text{head}}}$$:

$$
\begin{aligned}
\text{token at position } m:\quad q_m &\;\rightarrow\; R(m)\,q_m, \\
\text{token at position } n:\quad k_n &\;\rightarrow\; R(n)\,k_n.
\end{aligned}
$$

The value vector $$v_n$$ is left alone. In **"I love cats"**, **"cats"** is at $$m = 2$$, so its query becomes $$R(2)q_{\text{cats}}$$; **"love"** is at $$n = 1$$, so its key becomes $$R(1)k_{\text{love}}$$. After rotating $$q$$ and $$k$$, the attention head runs the usual scaled dot product, causal mask, softmax, and weighted sum over $$V$$.

{% include rope-attention-flow.html %}

### Why the score depends only on relative distance
{: data-toc-skip=""}

RoPE chooses $$R(\cdot)$$ so that for any two positions $$m$$ and $$n$$:

$$
R(m)^\top R(n) = R(n - m).
$$

Substitute the rotated vectors into the dot-product score:

$$
\begin{aligned}
\text{score}(m, n) &= \bigl(R(m)\,q_m\bigr)^\top \bigl(R(n)\,k_n\bigr) \\
&= q_m^\top R(m)^\top R(n)\, k_n \\
&= q_m^\top R(n - m)\, k_n.
\end{aligned}
$$

The absolute positions $$m$$ and $$n$$ vanish as separate variables and survive only through their difference $$n - m$$:

- In **"I love cats"**: **"cats"** is at $$m = 2$$, **"love"** is at $$n = 1$$, so $$n - m = -1$$ and the score is $$q_{\text{cats}}^\top R(-1)\, k_{\text{love}}$$.
- In **"Oh I love cats"**: **"cats"** is at $$m = 3$$, **"love"** is at $$n = 2$$, so $$n - m = -1$$ again, giving the exact same matrix $$R(-1)$$ and the exact same score!

### Absolute PE versus RoPE
{: data-toc-skip=""}

| Property | Absolute PE | RoPE |
| --- | --- | --- |
| **How it enters** | Add $$p_t$$ to the input embedding $$x_t + p_t$$ once | Multiply $$q_t, k_t$$ by $$R(t)$$ in every attention layer |
| **What it affects** | $$q$$, $$k$$, $$v$$, and MLPs all see position in the residual stream | Only $$q$$ and $$k$$ (only attention scores; $$v$$ is untouched) |
| **Score depends on** | Each word's absolute positions $$m$$ and $$n$$ | Relative distance $$n - m$$ |
| **Beyond training length** | Fails (learned table has no rows; sinusoidal degrades) | Still degrades out-of-the-box; requires scaling (PI, NTK, YaRN) |

> **Note:** Having scores depend only on $$n - m$$ does **not** make a RoPE model automatically generalize to texts longer than those seen during training. Past the training length, the model encounters relative distances and angle combinations it never saw during optimization, and perplexity still spikes unless you apply a context-extension method such as Position Interpolation, NTK-aware scaling, or YaRN.

## Why rotation matrices satisfy $$R(m)^\top R(n) = R(n - m)$$

To see *why* a matrix with $$R(m)^\top R(n) = R(n - m)$$ exists—and why it turns out to be a rotation—start in the simplest non-trivial case: two dimensions ($$d_{\text{head}} = 2$$).

### Rotating a 2D vector
{: data-toc-skip=""}

Here, $$\phi$$ (phi) is any angle in radians, and $$R(\phi)$$ is the standard $$2 \times 2$$ **rotation matrix** that turns a 2D vector $$x = \begin{pmatrix} x_1 \\ x_2 \end{pmatrix}$$ counter-clockwise by angle $$\phi$$ around the origin:

$$
R(\phi) = \begin{pmatrix} \cos\phi & -\sin\phi \\ \sin\phi & \cos\phi \end{pmatrix}.
$$

For example, multiplying the horizontal arrow $$\begin{pmatrix} 1 \\ 0 \end{pmatrix}$$ by $$R(\phi)$$ produces $$\begin{pmatrix} \cos\phi \\ \sin\phi \end{pmatrix}$$—the same length-1 arrow, tilted up by $$\phi$$.

How does this connect to position $$m$$? Throughout these notes, **$$m$$ is the integer position index of the token producing the query $$q$$** (and $$n$$ is the position index of the token producing the key $$k$$—two letters so we can tell them apart). In **"I love cats"**, **"love"** is at $$n = 1$$ and **"cats"** is at $$m = 2$$. RoPE turns a position index into an angle by multiplying it by a fixed angular speed $$\theta$$ (radians per token):

$$
\phi = m\theta,
$$

so $$R(m)$$ in the previous section is simply shorthand for $$R(m\theta)$$ in 2D (rotating **"love"** by $$1\theta$$ and **"cats"** by $$2\theta$$).

Two geometric facts about $$R(\phi)$$ do all the work for us:

1. **Rotations preserve vector length.** Every column of $$R(\phi)$$ has unit length ($$\cos^2\phi + \sin^2\phi = 1$$) and the two columns are perpendicular, so $$R(\phi)$$ is an *orthogonal matrix*: $$\|R(\phi)x\|_2 = \|x\|_2$$. Rotating $$q$$ and $$k$$ never blows up or shrinks their norms.
2. **Transposing reverses the angle.** Because $$\cos(-\phi) = \cos\phi$$ and $$\sin(-\phi) = -\sin\phi$$, taking the transpose flips the signs on the sines:

$$
R(\phi)^\top = \begin{pmatrix} \cos\phi & \sin\phi \\ -\sin\phi & \cos\phi \end{pmatrix} = R(-\phi) = R(\phi)^{-1}.
$$

### Deriving the relative-distance identity
{: data-toc-skip=""}

Now assign each position $$t$$ an angle proportional to $$t$$: $$\phi_t = t\theta$$ for a fixed base frequency $$\theta$$ (in radians per token). Multiply $$R(m\theta)^\top$$ by $$R(n\theta)$$:

$$
\begin{aligned}
R(m\theta)^\top R(n\theta) &= R(-m\theta)\,R(n\theta) \\
&= \begin{pmatrix} \cos m\theta & \sin m\theta \\ -\sin m\theta & \cos m\theta \end{pmatrix}
\begin{pmatrix} \cos n\theta & -\sin n\theta \\ \sin n\theta & \cos n\theta \end{pmatrix} \\
&= \begin{pmatrix} c_{11} & c_{12} \\ c_{21} & c_{22} \end{pmatrix},
\end{aligned}
$$

where each entry simplifies by the cosine and sine difference identities—$$\cos(a-b) = \cos a\cos b + \sin a\sin b$$ and $$\sin(a-b) = \sin a\cos b - \cos a\sin b$$:

$$
\begin{aligned}
c_{11} &= \cos m\theta\cos n\theta + \sin m\theta\sin n\theta = \cos\bigl((n-m)\theta\bigr), \\
c_{12} &= -\cos m\theta\sin n\theta + \sin m\theta\cos n\theta = -\sin\bigl((n-m)\theta\bigr), \\
c_{21} &= -\sin m\theta\cos n\theta + \cos m\theta\sin n\theta = \sin\bigl((n-m)\theta\bigr), \\
c_{22} &= \sin m\theta\sin n\theta + \cos m\theta\cos n\theta = \cos\bigl((n-m)\theta\bigr).
\end{aligned}
$$

Putting the four entries back together gives:

$$
\begin{aligned}
R(m\theta)^\top R(n\theta)
&= \begin{pmatrix} \cos\bigl((n-m)\theta\bigr) & -\sin\bigl((n-m)\theta\bigr) \\ \sin\bigl((n-m)\theta\bigr) & \cos\bigl((n-m)\theta\bigr) \end{pmatrix} \\
&= R\bigl((n - m)\theta\bigr).
\end{aligned}
$$

Geometrically, this is immediate. In **"I love cats"**, **"love"** ($$n=1$$) rotates by $$\theta$$ and **"cats"** ($$m=2$$) rotates by $$2\theta$$, leaving an angle of $$\theta$$ between them. In **"Oh I love cats"**, both words shift by $$+1$$, so *both* vectors rotate by an extra $$+\theta$$. Rotating two arrows together by the same angle preserves the angle between them and both of their lengths, so their dot product $$\|q\|\|k\|\cos(\Delta\phi)$$ cannot change.

<figure class="rope-visual">
  <img src="{{ '/assets/notes/rope/rope-2d-rotation-shift.svg' | relative_url }}" alt="Two 2D circle diagrams showing R(1)k and R(2)q in 'I love cats' versus R(2)k and R(3)q in 'Oh I love cats', both separated by the same angle theta." loading="lazy">
  <figcaption><strong>Shift invariance in 2D.</strong> Shifting both tokens by +1 rotates both <em>k</em><sub>love</sub> and <em>q</em><sub>cats</sub> by the same extra angle θ. Their lengths and the angle between them stay identical, so their dot product stays identical.</figcaption>
</figure>

### A small 2D example
{: data-toc-skip=""}

Let us plug in concrete numbers in 2D before scaling up to $$d_{\text{head}}$$ dimensions. Take $$\theta = 1\text{ rad/token}$$ and two tiny 2D vectors:

$$
q_{\text{cats}} = \begin{pmatrix} 1.0 \\ 0.0 \end{pmatrix}, \qquad
k_{\text{love}} = \begin{pmatrix} 0.5 \\ 1.0 \end{pmatrix}.
$$

The rotation matrices for positions 1, 2, and 3 are:

$$
\begin{aligned}
R(1) &= \begin{pmatrix} \cos 1 & -\sin 1 \\ \sin 1 & \cos 1 \end{pmatrix}
= \begin{pmatrix} 0.5403 & -0.8415 \\ 0.8415 & 0.5403 \end{pmatrix}, \\
R(2) &= \begin{pmatrix} \cos 2 & -\sin 2 \\ \sin 2 & \cos 2 \end{pmatrix}
= \begin{pmatrix} -0.4161 & -0.9093 \\ 0.9093 & -0.4161 \end{pmatrix}, \\
R(3) &= \begin{pmatrix} \cos 3 & -\sin 3 \\ \sin 3 & \cos 3 \end{pmatrix}
= \begin{pmatrix} -0.9900 & -0.1411 \\ 0.1411 & -0.9900 \end{pmatrix}.
\end{aligned}
$$

- **In "I love cats"** ($$n = 1$$ for **"love"**, $$m = 2$$ for **"cats"**):

$$
\begin{aligned}
R(2)q_{\text{cats}} &= \begin{pmatrix} -0.4161 & -0.9093 \\ 0.9093 & -0.4161 \end{pmatrix} \begin{pmatrix} 1.0 \\ 0.0 \end{pmatrix} = \begin{pmatrix} -0.4161 \\ 0.9093 \end{pmatrix}, \\
R(1)k_{\text{love}} &= \begin{pmatrix} 0.5403 & -0.8415 \\ 0.8415 & 0.5403 \end{pmatrix} \begin{pmatrix} 0.5 \\ 1.0 \end{pmatrix} = \begin{pmatrix} -0.5713 \\ 0.9610 \end{pmatrix},
\end{aligned}
$$

giving score $$(-0.4161)(-0.5713) + (0.9093)(0.9610) = 1.1116$$.

- **In "Oh I love cats"** ($$n = 2$$ for **"love"**, $$m = 3$$ for **"cats"**):

$$
\begin{aligned}
R(3)q_{\text{cats}} &= \begin{pmatrix} -0.9900 & -0.1411 \\ 0.1411 & -0.9900 \end{pmatrix} \begin{pmatrix} 1.0 \\ 0.0 \end{pmatrix} = \begin{pmatrix} -0.9900 \\ 0.1411 \end{pmatrix}, \\
R(2)k_{\text{love}} &= \begin{pmatrix} -0.4161 & -0.9093 \\ 0.9093 & -0.4161 \end{pmatrix} \begin{pmatrix} 0.5 \\ 1.0 \end{pmatrix} = \begin{pmatrix} -1.1174 \\ 0.0385 \end{pmatrix},
\end{aligned}
$$

giving score $$(-0.9900)(-1.1174) + (0.1411)(0.0385) = 1.1116$$.

Both sentences give the exact same score **1.1116**—matching the direct relative rotation:

$$
q_{\text{cats}}^\top R(-1)k_{\text{love}} = \begin{pmatrix} 1.0 & 0.0 \end{pmatrix} \begin{pmatrix} 0.5403 & 0.8415 \\ -0.8415 & 0.5403 \end{pmatrix} \begin{pmatrix} 0.5 \\ 1.0 \end{pmatrix} = 1.1116.
$$

## From 2D to $$d_{\text{head}}$$ dimensions

### What is $$d_{\text{head}}$$?
{: data-toc-skip=""}

In a Transformer, each word starts as one long hidden vector of width $$d_{\text{model}}$$ (for example, 512 numbers in a small model, or 4,096 in Llama-3 8B). Rather than running one giant attention calculation over all 512 numbers at once, the layer splits the work across $$h$$ parallel **attention heads**—say $$h = 8$$ heads—so different heads can specialize in different patterns (one head tracks verb–object pairs like *"love" → "cats"*, another tracks nearby punctuation, another tracks long-range references).

Each head gets its own smaller slice of width:

$$
d_{\text{head}} = \frac{d_{\text{model}}}{h} = \frac{512}{8} = 64.
$$

That number—**64** (or **128** in many modern LLMs, always even)—is $$d_{\text{head}}$$: the exact length of a single head's $$q$$, $$k$$, and $$v$$ vectors for one word. Because RoPE rotates $$q$$ and $$k$$ **inside each head separately**, it operates on vectors of length $$d_{\text{head}}$$.

### Splitting $$d_{\text{head}}$$ into 2D pairs
{: data-toc-skip=""}

We just saw why 2D rotation works so cleanly. Now suppose $$d_{\text{head}} = 64$$. Why not build one giant 64-dimensional rotation matrix? Two reasons:

1. In 64 dimensions there is no single "rotation angle"—a general orthogonal matrix mixes all 64 coordinates with one another and costs $$O(d_{\text{head}}^2)$$ work per token.
2. We don't need the coordinates to mix! A dot product of two 64D vectors is just the **sum** of 32 separate 2D dot products.

So RoPE takes the simplest possible route: it groups the $$d_{\text{head}}$$ coordinates two at a time into $$d_{\text{head}}/2$$ independent 2D pairs—like **32 separate 2D clocks** ticking side-by-side:

$$
(x_0, x_1),\quad (x_2, x_3),\quad \dots,\quad (x_{d_{\text{head}}-2}, x_{d_{\text{head}}-1}).
$$

Each pair $$j \in \{0, 1, \dots, d_{\text{head}}/2 - 1\}$$ rotates **only with its own partner** in its own 2D plane, at its own angular speed $$\theta_j$$, and never mixes with the other pairs.

<figure class="rope-visual">
  <img src="{{ '/assets/notes/rope/roformer-fig1-pairing.webp' | relative_url }}" alt="RoFormer Figure 1: each token's Query/Key vector of length d is divided into d/2 colored 2-element pairs, and each pair is rotated by m times theta_i according to the token's position m." loading="lazy">
  <figcaption><strong>Pairing coordinates across <em>d</em><sub>head</sub>.</strong> Each token row on the bottom-left has <em>d</em><sub>head</sub> squares (written <em>d</em> in the figure), grouped into <em>d</em><sub>head</sub> / 2 colored 2-square pairs. For position <em>m</em>, the green pair (<em>x</em><sub>1</sub>, <em>x</em><sub>2</sub>) rotates by <em>m</em>θ<sub>1</sub>, the pink pair by <em>m</em>θ<sub>2</sub>, and so on up to θ<sub><em>d</em>/2</sub>. Source: <a href="https://arxiv.org/abs/2104.09864">Su et al. (2021), Figure 1</a>.</figcaption>
</figure>

Because the full $$d_{\text{head}}$$-dimensional dot product simply adds up the dot products of those $$d_{\text{head}}/2$$ pairs, and each pair $$j$$ obeys the 2D identity $$R(m\theta_j)^\top R(n\theta_j) = R\bigl((n - m)\theta_j\bigr)$$ on its own, the whole sum depends only on $$n - m$$:

$$
\begin{aligned}
\bigl(R(m)q\bigr)^\top \bigl(R(n)k\bigr)
&= \sum_{j=0}^{d_{\text{head}}/2 - 1} \bigl(R(m\theta_j)\, q^{(j)}\bigr)^\top \bigl(R(n\theta_j)\, k^{(j)}\bigr) \\
&= \sum_{j=0}^{d_{\text{head}}/2 - 1} \bigl(q^{(j)}\bigr)^\top R\bigl((n - m)\theta_j\bigr)\, k^{(j)},
\end{aligned}
$$

where $$q^{(j)} = (q_{2j}, q_{2j+1})^\top$$ and $$k^{(j)} = (k_{2j}, k_{2j+1})^\top$$ are the $$j$$-th 2D pair.

If you stack all $$d_{\text{head}}/2$$ independent $$2 \times 2$$ rotations into one $$d_{\text{head}} \times d_{\text{head}}$$ matrix $$R_{\Theta, m}^{d_{\text{head}}}$$, you get a **block-diagonal** matrix—$$2 \times 2$$ rotation blocks down the main diagonal and zeros everywhere else:

$$
R_{\Theta, m}^{d_{\text{head}}} =
\begin{pmatrix}
R(m\theta_0) & 0 & \cdots & 0 \\
0 & R(m\theta_1) & \cdots & 0 \\
\vdots & \vdots & \ddots & \vdots \\
0 & 0 & \cdots & R(m\theta_{d_{\text{head}}/2 - 1})
\end{pmatrix},
$$

which immediately satisfies $$\bigl(R_{\Theta, m}^{d_{\text{head}}}\bigr)^\top R_{\Theta, n}^{d_{\text{head}}} = R_{\Theta, n - m}^{d_{\text{head}}}$$. And because almost every entry in that matrix is zero, we never actually construct it in code.

### The frequency schedule: fast local pairs and slow global pairs
{: data-toc-skip=""}

Following the sinusoidal schedule from Vaswani et al. (2017), Su et al. (2021) set the angular speeds to a geometric progression:

$$
\theta_j = 10000^{-2j / d_{\text{head}}}, \qquad j = 0, 1, \dots, \frac{d_{\text{head}}}{2} - 1.
$$

- **Early pairs ($$j$$ near 0)** have $$\theta_j \approx 1\text{ rad/token}$$. They spin quickly—completing a full $$2\pi$$ turn every ~6.3 tokens—making them sensitive to fine-grained local order (such as distinguishing **"love"** 1 token back from 2 tokens back).
- **Late pairs ($$j$$ near $$d_{\text{head}}/2 - 1$$)** have $$\theta_j \approx 10^{-4}\text{ rad/token}$$. They spin very slowly—taking tens of thousands of tokens for a full turn—so they encode coarse, long-range relative distance without wrapping around quickly.

<figure class="rope-visual">
  <img src="{{ '/assets/notes/rope/rope-offset-scores.svg' | relative_url }}" alt="Line plot of pair dot products over relative offsets 0 to 12 for a fast pair at 1 rad/token and a slow pair at 0.01 rad/token." loading="lazy">
  <figcaption><strong>Fast versus slow coordinate pairs.</strong> In a 4D head (<em>d</em><sub>head</sub> = 4), pair 0 spins at θ<sub>0</sub> = 1 rad/token and oscillates rapidly across nearby offsets, while pair 1 spins at θ<sub>1</sub> = 0.01 rad/token and changes smoothly over short distances.</figcaption>
</figure>

### Computing RoPE in $$O(d_{\text{head}})$$ without building a matrix
{: data-toc-skip=""}

Because $$R_{\Theta, m}^{d_{\text{head}}}$$ is almost all zeros, implementations never construct the $$d_{\text{head}} \times d_{\text{head}}$$ matrix. For each pair $$(x_{2j}, x_{2j+1})$$, multiplying by $$R(m\theta_j)$$ is just two elementwise operations:

$$
\begin{pmatrix} x'_{2j} \\ x'_{2j+1} \end{pmatrix}
=
\begin{pmatrix} x_{2j} \\ x_{2j+1} \end{pmatrix} \cos(m\theta_j)
+
\begin{pmatrix} -x_{2j+1} \\ x_{2j} \end{pmatrix} \sin(m\theta_j).
$$

Vectorized across the whole vector, RoPE costs only two elementwise multiplications and one addition—$$O(d_{\text{head}})$$ time and memory.

> **Interleaved vs. split-half pairing.** The original RoFormer paper pairs adjacent coordinates $$(x_0, x_1), (x_2, x_3), \dots$$. Many modern codebases (such as Llama and HuggingFace `transformers`) instead pair the first half with the second half: $$(x_0, x_{d/2}), (x_1, x_{d/2+1}), \dots$$, because `torch.cat((-x2, x1), dim=-1)` is slightly cleaner to slice. As long as $$q$$ and $$k$$ use the same pairing—and pretrained weights are not mixed across conventions—the two formulations are mathematically identical up to permuting the head's dimensions.

## Worked numerical example

Let us verify the shift invariance on a concrete $$d_{\text{head}} = 4$$ example (checked in Python). With $$d_{\text{head}} = 4$$, there are two 2D pairs with angular speeds:

$$
\theta_0 = 10000^{0} = 1\text{ rad/token}, \qquad \theta_1 = 10000^{-2/4} = 0.01\text{ rad/token}.
$$

Suppose our unrotated query for **"cats"** and key for **"love"** are:

$$
q_{\text{cats}} = \begin{pmatrix} 1.0 \\ 0.0 \\ 2.0 \\ 1.0 \end{pmatrix}, \qquad
k_{\text{love}} = \begin{pmatrix} 0.5 \\ 1.0 \\ 1.0 \\ 0.5 \end{pmatrix}.
$$

Without RoPE, their dot product is $$1.0(0.5) + 0.0(1.0) + 2.0(1.0) + 1.0(0.5) = 3.0$$.

**Case 1: "I love cats" ($$n = 1$$ for "love", $$m = 2$$ for "cats")**

- Rotate $$q_{\text{cats}}$$ by $$m = 2$$ (angles $$2\text{ rad}$$ and $$0.02\text{ rad}$$):
  - Pair 0: $$(1\cos 2 - 0\sin 2,\; 1\sin 2 + 0\cos 2) = (-0.4161,\; 0.9093)$$
  - Pair 1: $$(2\cos 0.02 - 1\sin 0.02,\; 2\sin 0.02 + 1\cos 0.02) = (1.9796,\; 1.0398)$$
- Rotate $$k_{\text{love}}$$ by $$n = 1$$ (angles $$1\text{ rad}$$ and $$0.01\text{ rad}$$):
  - Pair 0: $$(0.5\cos 1 - 1\sin 1,\; 0.5\sin 1 + 1\cos 1) = (-0.5713,\; 0.9610)$$
  - Pair 1: $$(1\cos 0.01 - 0.5\sin 0.01,\; 1\sin 0.01 + 0.5\cos 0.01) = (0.9950,\; 0.5100)$$
- Dot product:

$$
\begin{aligned}
(-0.4161)(-0.5713) &+ (0.9093)(0.9610) \\
&+ (1.9796)(0.9950) + (1.0398)(0.5100) = 3.6115.
\end{aligned}
$$

**Case 2: "Oh I love cats" ($$n = 2$$ for "love", $$m = 3$$ for "cats")**

- $$R(3)q_{\text{cats}} = (-0.9900,\; 0.1411,\; 1.9691,\; 1.0595)$$
- $$R(2)k_{\text{love}} = (-1.1174,\; 0.0385,\; 0.9898,\; 0.5199)$$
- Dot product:

$$
\begin{aligned}
(-0.9900)(-1.1174) &+ (0.1411)(0.0385) \\
&+ (1.9691)(0.9898) + (1.0595)(0.5199) = 3.6115.
\end{aligned}
$$

**Direct relative check ($$n - m = -1$$):** Rotating $$k_{\text{love}}$$ by $$-1$$ gives $$R(-1)k_{\text{love}} = (1.1116,\; 0.1196,\; 1.0049,\; 0.4900)$$, and dotting directly with unrotated $$q_{\text{cats}}$$ gives $$1.0(1.1116) + 0 + 2.0(1.0049) + 1.0(0.4900) = 3.6115$$. All three match to full floating-point precision.

## System integration and context extension

### KV-cache compatibility at inference
{: data-toc-skip=""}

During autoregressive decoding, each past token's key and value are cached so they do not have to be recomputed at every step. Because RoPE multiplies $$k_n$$ by $$R(n)$$—which depends *only* on token $$n$$'s own position—you can store the **already-rotated** key $$k'_n = R(n)k_n$$ directly in the KV cache. When generating token $$m$$, the model only computes and rotates $$q'_m = R(m)q_m$$ and $$k'_m = R(m)k_m$$, appends $$(k'_m, v_m)$$ to the cache, and dots $$q'_m$$ with every cached $$k'_n$$.

{% include rope-cache-demo.html %}

### Empirical findings and adoption
{: data-toc-skip=""}

In the original RoFormer experiments (Su et al., 2021), RoPE outperformed sinusoidal absolute PE on WMT14 English-to-German translation, converged faster on masked language modeling, and improved long-text classification on CAIL2019-SCM when sequences exceeded 512 tokens. Shortly after, EleutherAI's independent evaluation ([Rotary Embeddings: A Relative Revolution](https://blog.eleuther.ai/rotary-embeddings/)) showed faster convergence and lower validation loss on autoregressive language modeling compared to learned absolute PE and T5-style relative biases, while also confirming compatibility with linear attention (Performer). Those results led directly to RoPE's adoption across GPT-NeoX, PaLM, Llama, Qwen, Mistral, and Gemma.

### Extending RoPE beyond the training context
{: data-toc-skip=""}

Because a model trained at context length $$L$$ has never seen relative angles larger than $$L\theta_j$$, feeding it a longer prompt causes attention scores to collapse unless the angles are rescaled. Three widely used extensions build directly on RoPE:

- **Position Interpolation (PI; [Chen et al., 2023](https://arxiv.org/abs/2306.15595)):** Linearly down-scales position indices $$t \rightarrow t \cdot (L / L')$$ so all positions fit inside the original training range $$[0, L]$$, requiring only a brief fine-tune (~1,000 steps).
- **NTK-aware scaling:** Instead of scaling all frequencies equally (which blurs local, high-frequency pairs), increases the base $$10000$$ so slow pairs stretch more while fast local pairs stay sharp.
- **YaRN ([Peng et al., 2023](https://arxiv.org/abs/2309.00071)):** Combines frequency-band partitioning ("NTK-by-parts"—leaving high frequencies unscaled, interpolating low frequencies, and blending the middle) with an attention temperature scale, reaching 64k–128k contexts with roughly 10x fewer tokens than full-sequence fine-tuning.

Modern open-weights models also frequently raise the base frequency directly during pretraining or mid-training (for example, Llama 3 uses a base of 500,000 instead of 10,000) to support longer contexts natively.

## Further reading

### Primary sources
{: data-toc-skip=""}
- **RoFormer paper:** [Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding* (arXiv:2104.09864, 2021)](https://arxiv.org/abs/2104.09864) — Introduces RoPE, the complex-plane derivation, block-diagonal extension, long-term decay bound, and WMT14/GLUE/CAIL2019 experiments.
- **EleutherAI launch post:** [Biderman et al., *Rotary Embeddings: A Relative Revolution* (EleutherAI Blog, 2021)](https://blog.eleuther.ai/rotary-embeddings/) — Clear intuition, empirical autoregressive benchmarks, and linear-attention compatibility.

### Foundations
{: data-toc-skip=""}
- **Original Transformer:** [Vaswani et al., *Attention Is All You Need* (arXiv:1706.03762, 2017)](https://arxiv.org/abs/1706.03762) — Introduces self-attention and sinusoidal absolute position encodings with the $$10000^{-2j/d}$$ frequency schedule.
- **Relative position representations:** [Shaw et al., *Self-Attention with Relative Position Representations* (arXiv:1803.02155, 2018)](https://arxiv.org/abs/1803.02155) — Early learned relative-distance bias added directly to attention calculations.

### Walkthroughs & code
{: data-toc-skip=""}
- **HuggingFace RoFormer / Llama RoPE:** [HuggingFace Transformers — RoFormer docs](https://huggingface.co/docs/transformers/model_doc/roformer) — Reference implementation showing the interleaved vs. split-half `rotate_half` convention.
- **Annotated Transformer / D2L:** [Dive into Deep Learning — Positional Encoding](https://d2l.ai/chapter_attention-mechanisms-and-transformers/self-attention-and-positional-encoding.html) — Visualizes the geometric frequency bank shared by sinusoidal PE and RoPE.

### Context-length extension & follow-ups
{: data-toc-skip=""}
- **Position Interpolation:** [Chen et al., *Extending Context Window of Large Language Models via Positional Interpolation* (arXiv:2306.15595, 2023)](https://arxiv.org/abs/2306.15595) — Linearly down-scales position indices to fit within the pretrained range.
- **YaRN:** [Peng et al., *YaRN: Efficient Context Window Extension of Large Language Models* (arXiv:2309.00071, 2023)](https://arxiv.org/abs/2309.00071) — NTK-by-parts frequency-band scaling and attention temperature adjustment for 64k–128k contexts.
