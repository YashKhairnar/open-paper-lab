---
title: "Attention Is All You Need"
summary: "A mathematical walkthrough of the 2017 Transformer, from token embeddings and attention scores to training and beam search."
math: true
---

*Vaswani et al., NeurIPS 2017.* These notes follow a sequence through the original encoder–decoder Transformer and derive the operations along the way. The running example is one attention head updating the token *bank* in *the bank lends*. [Read the original paper](https://arxiv.org/html/1706.03762)

<nav class="note-toc" aria-label="Table of contents" markdown="1">
**On this page**

1. Contents
{:toc}
</nav>

## Why replace recurrence?

In a recurrent encoder, the state for position $$t$$ depends on the state at position $$t-1$$. Even with the whole input available, the encoder must work through this chain in order.

$$
h_t=f_\theta(h_{t-1},e(x_t)).
$$

In a basic encoder–decoder, the decoder was given a fixed-width summary of the source. Bahdanau attention instead gave it a fresh weighted sum of encoder states for each target step. A learned scoring network compares the decoder state $$s_{t-1}$$ with each source state $$h_j$$.

$$
\begin{aligned}
e_{tj} &= v_a^\top \tanh(W_s s_{t-1}+W_h h_j), \\
a_{tj} &= \frac{\exp(e_{tj})}{\sum_k \exp(e_{tk})}, \\
c_t &= \sum_j a_{tj}h_j.
\end{aligned}
$$

This addressed the fixed-vector bottleneck while leaving recurrent computation in both stacks. The Transformer keeps the idea of retrieving a weighted mixture and uses it **inside** each sequence as well as **between** the source and target. An encoder position can read a distant source position in one layer, and the positions in that layer can be computed together. The decoder still defines a conditional autoregressive model.

$$
p_\theta(y\mid x)=\prod_{t=1}^{m}p_\theta(y_t\mid y_{<t},x).
$$

Parallelizing computation across **known** target prefixes during training preserves this factorization. Generating new prefixes at inference still requires sequential decisions. [Bahdanau et al.](https://arxiv.org/abs/1409.0473) · [Transformer paper, §§1–2 and 4](https://arxiv.org/html/1706.03762#S1)

Attention also has a choice about **which positions to score**. Lilian Weng’s survey distinguishes Luong’s global attention, which scores the full source, from its local variant, which predicts an alignment position and scores a window around it. That distinction is useful here because the Transformer makes a separate choice about **how to score** a pair of positions, using a scaled dot product. [Lil’Log, global versus local attention](https://lilianweng.github.io/posts/2018-06-24-attention/#global-vs-local-attention) · [Luong et al., §§3.1–3.2](https://aclanthology.org/D15-1166/)

## Scaled dot-product attention

### Where Q, K, and V come from

A token lookup is shared across occurrences. The same token ID for *bank* starts with the same learned vector in *river bank* and *bank loan*. Position and the other tokens can change its hidden state. In a self-attention layer, let $$X\in\mathbb{R}^{n\times d_{\text{model}}}$$ contain the current hidden vectors, one row per position. A head learns three projections.

$$
\begin{aligned}
Q &= XW^Q,& W^Q &\in\mathbb{R}^{d_{\text{model}}\times d_k},\\
K &= XW^K,& W^K &\in\mathbb{R}^{d_{\text{model}}\times d_k},\\
V &= XW^V,& W^V &\in\mathbb{R}^{d_{\text{model}}\times d_v}.
\end{aligned}
$$

For query position $$i$$, $$q_i$$ selects information. Each key $$k_j$$ describes the features on which position $$j$$ can be matched. Its value $$v_j$$ supplies the vector actually mixed into the output. Separate projections let the model choose one set of features for routing and another for the information it passes along. The same matrices apply at every position in the head. The vectors vary with the input, and the projection matrices learn from the translation loss. Later layers project hidden states from the preceding layer.

Grant Sanderson’s *fluffy blue creature* example gives the two roles concrete meaning. The query from *creature* could give high scores to the keys from *fluffy* and *blue*. The values of those adjectives can then carry features about texture and color into the update. The query–key match determines the coefficient on each update. [3Blue1Brown, Attention in transformers](https://www.3blue1brown.com/lessons/attention/)

<figure class="paper-figure">
  <img src="{{ '/assets/alammar-query-key-value.png' | relative_url }}" alt="For each of the query, key, and value projections, the same two-row input matrix is multiplied by a separate learned weight matrix." width="390" loading="lazy">
  <figcaption>Each projection starts from the same input rows. Jay Alammar, <a href="https://jalammar.github.io/illustrated-transformer/#matrix-calculation-of-self-attention">The Illustrated Transformer</a> · <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>.</figcaption>
</figure>

A dot product is a learned compatibility score here because both of its inputs are projected. In terms of the original hidden rows, the score can be written as a bilinear form.

$$
q_i k_j^\top
=x_i W^Q (W^K)^\top x_j^\top.
$$

With distinct query and key projections the scores can be directional. A token that reads another token strongly need not receive the same weight in the reverse direction. [Transformer paper, §3.2](https://arxiv.org/html/1706.03762#S3.SS2) · [Jay Alammar’s illustrated attention walkthrough](https://jalammar.github.io/illustrated-transformer/#self-attention-in-detail)

### From scores to output

<figure class="paper-figure">
  <img src="{{ '/assets/vaswani-2017-scaled-attention.png' | relative_url }}" alt="The paper's pipeline multiplies queries by transposed keys, scales and optionally masks the scores, applies softmax, and multiplies the weights by values." width="330" loading="lazy">
  <figcaption>Scaled dot-product attention. Vaswani et al., <a href="https://arxiv.org/html/1706.03762#S3.F2">Figure 2, left</a>.</figcaption>
</figure>

Let $$n_q$$ be the number of queries and $$n_k$$ the number of keys and values. They are the same in self-attention and can differ in cross-attention. Define $$M_{ij}$$ to be zero on allowed pairs and negative infinity on blocked pairs.

$$
\begin{aligned}
S &= \frac{QK^\top}{\sqrt{d_k}}+M,\\
a_{ij} &= \frac{\exp(S_{ij})}{\sum_{\ell=1}^{n_k}\exp(S_{i\ell})},\\
o_i &= \sum_{j=1}^{n_k} a_{ij}v_j,\qquad O=AV.
\end{aligned}
$$

The shape check tells you which axis receives softmax and what survives the multiplication.

| Quantity | Shape | Meaning |
| --- | --- | --- |
| $$Q$$ | $$n_q\times d_k$$ | One row per position asking a question |
| $$K$$ | $$n_k\times d_k$$ | One row per position that can be matched |
| $$V$$ | $$n_k\times d_v$$ | One value row per key row |
| $$S,A$$ | $$n_q\times n_k$$ | One row of scores or weights per query |
| $$O$$ | $$n_q\times d_v$$ | One new value vector per query |

Softmax runs across the **key axis**. Each row sums to one, so before any dropout a head’s output for one query is a convex combination of the available values. Subtracting the largest finite logit in each row before exponentiating gives the same weights and prevents overflow. A row with every position masked needs explicit handling, since softmax on all negative infinities is undefined. [Transformer paper, §3.2.1](https://arxiv.org/html/1706.03762#S3.SS2.SSS1) · [Nick Higham on stable softmax](https://nhigham.com/2021/01/12/what-is-the-softmax-function/)

### Why divide by the square root of the key width?

Suppose the components of $$q$$ and $$k$$ are mutually independent with mean zero and variance one. Then $$\operatorname{Var}(q_\ell k_\ell)=1$$. The variance of the sum grows with the number of terms, and its standard deviation grows as the square root.

$$
\begin{aligned}
\operatorname{Var}(qk^\top)
&=\operatorname{Var}\left(\sum_{\ell=1}^{d_k}q_\ell k_\ell\right)=d_k,\\
\operatorname{Var}\left(\frac{qk^\top}{\sqrt{d_k}}\right)&=1.
\end{aligned}
$$

The independence assumptions explain the scale choice. Trained activations need not satisfy them exactly. The practical concern is softmax saturation: a large gap between scores can push one weight close to one and the others close to zero. For a single query row with logits $$s$$, the softmax Jacobian is

$$
\frac{\partial a_j}{\partial s_k}
=a_j(\delta_{jk}-a_k).
$$

When the distribution approaches a one-hot vector, these derivatives become small, making the routing weights harder to change locally. Scaling controls the typical logit spread as head width changes. Dot products can also be computed for all query–key pairs with a batched matrix multiplication. Additive attention instead uses a learned scoring network for each pair. [Transformer paper, §3.2.1 and footnote 4](https://arxiv.org/html/1706.03762#S3.SS2.SSS1)

### Work through one query

Follow *bank* in *the bank lends*. The vectors are illustrative and two-dimensional. Raschka’s notebook starts with a useful debugging exercise: temporarily use the same input vectors for queries, keys, and values, compute one row by hand, then compare it with the corresponding row of the batched calculation. After that check, introduce the three learned projections. The example here starts with the vectors after projection. [Raschka, chapter 3, §§3.3–3.4](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/ch03.ipynb)

{% include self-attention-steps.html %}

In this example, the two output coordinates are

$$
\begin{aligned}
o_{\text{bank},1}&\approx 0.140(1)+0.284(1)+0.576(0)=0.424,\\
o_{\text{bank},2}&\approx 0.140(1)+0.284(0)+0.576(2)=1.292.
\end{aligned}
$$

*Lends* dominates the second output coordinate because it has both the largest attention weight and a large second value component. Attention is linear in $$V$$ **for fixed** $$A$$. The full self-attention operation is nonlinear in $$X$$ because changing $$X$$ can change the weights as well as the values.

## Multi-head attention

A single head uses one weight distribution per query to mix all its value features. Multiple heads can use different routing distributions and feature projections. For instance, two heads can follow different relationships involving *telescope* in *the man saw the astronomer with a telescope*. That illustrates capacity rather than an assigned role. During training some heads can learn overlapping patterns.

<figure class="paper-figure">
  <img src="{{ '/assets/vaswani-2017-multi-head.png' | relative_url }}" alt="The paper shows query, key, and value inputs projected into several parallel attention heads. Their outputs are concatenated and projected again." width="380" loading="lazy">
  <figcaption>Multi-head attention. Vaswani et al., <a href="https://arxiv.org/html/1706.03762#S3.F2">Figure 2, right</a>.</figcaption>
</figure>

Write $$X_Q$$ for the sequence supplying queries and $$X_{KV}$$ for the sequence supplying keys and values. For each head $$r$$,

$$
H_r=\operatorname{Attention}(X_QW_r^Q,\;X_{KV}W_r^K,\;X_{KV}W_r^V;\,M).
$$

Concatenate the outputs **along the feature axis** and project back to the model width.

$$
\operatorname{MHA}(X_Q,X_{KV};M)
=[H_1\mid\cdots\mid H_h]W^O,\qquad
W^O\in\mathbb{R}^{(h d_v)\times d_{\text{model}}}.
$$

In the base model, $$h=8$$ and $$d_k=d_v=512/8=64$$. Each head gives $$n_q\times64$$, concatenation gives $$n_q\times512$$, and the output projection lets the model mix features from all eight heads. In batched code, the score tensor is typically $$[B,h,n_q,n_k]$$. Splitting the model width means the score and value multiplications across all heads have a similar arithmetic cost to a single full-width head, since $$h d_k=h d_v=d_{\text{model}}$$. Each head still has its own score matrix. [Transformer paper, §3.2.2](https://arxiv.org/html/1706.03762#S3.SS2.SSS2) · [The Annotated Transformer’s multi-head implementation](https://nlp.seas.harvard.edu/annotated-transformer/#multi-head-attention)

### Two implementation details worth checking

1. **Separate the head axis before doing attention.** Bloem’s implementation first reshapes the projection to $$[B,n,h,d_k]$$, transposes to $$[B,h,n,d_k]$$, then folds the batch and head axes together for a batched matrix multiplication. Each batch–head pair now gets its own score matrix. [Peter Bloem, Transformers from scratch](https://peterbloem.nl/blog/transformers)
2. **The two transposes do different jobs.** The VU lab distinguishes moving the head axis next to the batch axis from swapping the final two axes of $$K$$ for $$QK^\top$$. After mixing values, move the head axis back next to the feature axis before flattening. Otherwise the reshape can join positions instead of head features. [VU NLP, Transformer from Scratch](https://cltl.github.io/vunlp_tutorials/nlp_transformer_tutorials/NLP_Lab2_Building_Transformers.html)

### What a head reads and writes

The output projection can be split into row blocks $$W^O_r$$, one for each head. With the row-vector convention used here, multiplying the concatenation by $$W^O$$ is equivalent to summing each projected head output.

$$
[H_1\mid\cdots\mid H_h]W^O
=\sum_{r=1}^{h} H_r W_r^O
=\sum_{r=1}^{h} A_r X_{KV}(W_r^V W_r^O).
$$

This is the distinction used in *Transformer Circuits*. The query–key map determines $$A_r$$, which controls where the head reads. The value and output projections combine into $$W_r^V W_r^O$$, which controls what it writes. That composite feature map has rank at most $$d_v$$ because the head passes information through a $$d_v$$-dimensional space. [Elhage et al., A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)

### Read an attention visualization

<figure class="paper-figure">
  <img src="{{ '/assets/alammar-self-attention-map.png' | relative_url }}" alt="An encoder self-attention visualization with it selected on the right and lines connecting it to source tokens on the left. Several prominent lines lead toward the opening phrase The animal." width="437" height="413" loading="lazy">
  <figcaption>Start at <em>it</em> on the right and follow the orange lines to the source tokens on the left. Stronger color shows greater attention weight in the selected head. Jay Alammar, <a href="https://jalammar.github.io/illustrated-transformer/#self-attention-at-a-high-level">The Illustrated Transformer</a> · <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>.</figcaption>
</figure>

Google’s release post compares translation examples where *it* refers to the animal in one sentence and the street in another. French makes the distinction visible in the output because the nouns have different grammatical genders. The authors show how one trained encoder head’s weights for *it* change with the sentence. To inspect a model yourself, BertViz’s head view shows the links between query and key positions, and its neuron view breaks a match into individual query and key components. Read the links as weights on values, then use the value–output map above to reason about the information those weights move. [Google Research, Flow of Information](https://research.google/blog/transformer-a-novel-neural-network-architecture-for-language-understanding/) · [BertViz, head and neuron views](https://github.com/jessevig/bertviz#-quick-tour)

## Embeddings and position

### Why the attention rule needs an order signal

Unmasked self-attention without positional information is permutation equivariant. If $$P$$ permutes the input rows, it permutes $$Q,K,V$$ together. The score matrix becomes $$PSP^\top$$, and row-wise softmax becomes $$PAP^\top$$. Multiplying by $$PV$$ gives $$PAV$$. The output is the same computation in a different row order. A causal mask introduces a directional constraint in the decoder, and the original model supplies explicit positional vectors to both stacks. [Transformer paper, §3.5](https://arxiv.org/html/1706.03762#S3.SS5)

The Stanford notes give a way to see the same symmetry in one softmax row. Hold the query token fixed and reorder its context. Each key still has the same score, and the denominator just adds the same exponentials in a different order. The weights follow their tokens as those tokens move. Positional information breaks this symmetry by changing the vectors used to compute the scores. [Stanford CS224N, pp. 5–7](https://web.stanford.edu/class/cs224n/readings/cs224n-self-attention-transformers-2023_draft.pdf#page=5)

### The sinusoidal design

Let $$E$$ be the learned token embedding table. The paper scales the lookup by $$\sqrt{d_{\text{model}}}$$ and adds a position vector of the same width at the bottom of each stack. This embedding multiplier is separate from the attention divisor $$\sqrt{d_k}$$.

$$
X^{(0)}_p=\sqrt{d_{\text{model}}}\,E[x_p]+PE(p).
$$

The paper chooses fixed sine–cosine pairs. The two channels in each pair share a frequency.

$$
\begin{aligned}
\omega_i &= 10000^{-2i/d_{\text{model}}},\\
PE(p,2i)&=\sin(p\omega_i),\\
PE(p,2i+1)&=\cos(p\omega_i).
\end{aligned}
$$

Each component stays between minus one and one. Small $$i$$ gives a short wavelength and a rapidly changing signal. Large $$i$$ gives a slowly changing signal. Adding the vector preserves the hidden width and makes token identity and position available jointly to every downstream projection. The wavelengths form a geometric progression, giving a range of scales through one fixed formula.

<figure class="paper-figure">
  <img src="{{ '/assets/d2l-positional-encoding.svg' | relative_url }}" alt="Sinusoidal positional encoding heat map with token position on the vertical axis and feature dimension on the horizontal axis. The colors change faster down the leftmost columns and more slowly down the rightmost columns." width="390" loading="lazy">
  <figcaption>Read down a column to see how one feature changes as position increases. Aston Zhang, Zachary C. Lipton, Mu Li, and Alexander J. Smola, <a href="https://classic.d2l.ai/chapter_attention-mechanisms/self-attention-and-positional-encoding.html#absolute-positional-information">Dive into Deep Learning</a> · <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.</figcaption>
</figure>

For an offset $$\Delta$$, the sine and cosine addition rules give a matrix independent of the starting position $$p$$.

$$
\begin{bmatrix}
\sin((p+\Delta)\omega_i)\\
\cos((p+\Delta)\omega_i)
\end{bmatrix}
=
\begin{bmatrix}
\cos(\Delta\omega_i)&\sin(\Delta\omega_i)\\
-\sin(\Delta\omega_i)&\cos(\Delta\omega_i)
\end{bmatrix}
\begin{bmatrix}
\sin(p\omega_i)\\
\cos(p\omega_i)
\end{bmatrix}.
$$

The dot product between two positional pairs is also $$\cos((p-q)\omega_i)$$. These identities make relative offsets accessible from absolute position features. [Dive into Deep Learning, §10.6.3.2](https://classic.d2l.ai/chapter_attention-mechanisms/self-attention-and-positional-encoding.html#relative-positional-information)

The authors found learned positions performed similarly on their development set. They chose sinusoids partly because the same function can be evaluated at unseen positions. That makes extrapolation possible at the encoding level. The trained model’s behavior at those positions is an empirical question. [Transformer paper, §§3.4–3.5 and Table 3](https://arxiv.org/html/1706.03762#S3.SS5) · [Positional encoding code in this repo](https://github.com/YashKhairnar/open-paper-lab/blob/main/Attention%20is%20all%20you%20need/pos_encoding.py)

## Building the encoder and decoder

<figure class="paper-figure">
  <img src="{{ '/assets/vaswani-2017-transformer.png' | relative_url }}" alt="The original Transformer architecture with six encoder and decoder layers. Encoder output feeds every decoder cross-attention layer. The decoder uses causal self-attention and a vocabulary projection." width="500" loading="lazy">
  <figcaption>The original encoder–decoder architecture. Vaswani et al., <a href="https://arxiv.org/html/1706.03762#S3.F1">Figure 1</a>. Read from the bottom up.</figcaption>
</figure>

### The three kinds of attention

| Sublayer | Query input | Key and value input | Score shape per head |
| --- | --- | --- | --- |
| Encoder self-attention | Source hidden states | Same source hidden states | $$n\times n$$ |
| Decoder masked self-attention | Target hidden states | Same target hidden states | $$m\times m$$ |
| Decoder cross-attention | Decoder states after masked self-attention | Final encoder output | $$m\times n$$ |

Encoder self-attention reads all valid source keys. Decoder self-attention reads valid target keys up to and including the query position. Cross-attention reads valid source keys for each target query. Every decoder layer reads the same encoder output, with its own learned key and value projections. This is where a target position can align to source tokens regardless of the source and target lengths.

The mask is added before softmax. For a target self-attention row indexed by $$i$$ and key indexed by $$j$$,

$$
M_{ij}=
\begin{cases}
0, & j\le i \text{ and key }j\text{ is valid},\\
-\infty, & \text{otherwise}.
\end{cases}
$$

For four valid positions, this is the causal part of the mask.

$$
\begin{bmatrix}
0&-\infty&-\infty&-\infty\\
0&0&-\infty&-\infty\\
0&0&0&-\infty\\
0&0&0&0
\end{bmatrix}.
$$

<figure class="paper-figure">
  <a href="{{ '/assets/alammar-causal-mask.png' | relative_url }}"><img src="{{ '/assets/alammar-causal-mask.png' | relative_url }}" alt="Two four-by-four score matrices before softmax. The mask replaces entries strictly above the diagonal with negative infinity and leaves all other scores unchanged." width="1440" height="430" loading="lazy"></a>
  <figcaption>Read row two across both matrices. The first two scores stay 0.19 and 0.50, and the two future positions become negative infinity. Row-wise softmax gives those future positions zero weight. Select the figure to see it full size. Jay Alammar, <a href="https://jalammar.github.io/illustrated-gpt2/#the-illustrated-masked-self-attention">The Illustrated GPT-2</a> · <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>.</figcaption>
</figure>

Padding masks remove padded keys even in attention layers that can otherwise read the entire sequence. Target padding positions are excluded from the loss. Check what a Boolean mask means at the API boundary. In PyTorch, `True` in `scaled_dot_product_attention` keeps an attention pair, while `True` in `MultiheadAttention`’s key-padding mask blocks a key. [Transformer paper, §§3.1–3.2.3](https://arxiv.org/html/1706.03762#S3) · [Harvard NLP’s masking walkthrough](https://nlp.seas.harvard.edu/annotated-transformer/#batches-and-masking) · [PyTorch mask conventions](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html)

### Feed-forward networks transform one token at a time

Attention mixes information **across sequence positions**. The position-wise feed-forward network mixes **features inside one position**. It applies the same two learned transformations to all rows in its layer, and each layer has its own weights.

$$
\begin{aligned}
\operatorname{FFN}(z)&=\operatorname{ReLU}(zW_1+b_1)W_2+b_2,\\
W_1&\in\mathbb{R}^{d_{\text{model}}\times d_{\text{ff}}},\qquad
W_2\in\mathbb{R}^{d_{\text{ff}}\times d_{\text{model}}}.
\end{aligned}
$$

The base dimensions are $$512\to2048\to512$$. Expansion gives the model more hidden features to combine, ReLU gates those features based on the current token’s context, and projection returns to the width required by the residual stream. The FFN itself never reads another position. Its input can already contain information from any position allowed by attention. [Transformer paper, §3.3](https://arxiv.org/html/1706.03762#S3.SS3)

### Residual connections and LayerNorm

The original paper uses **post-norm**. For each attention or feed-forward sublayer $$F$$, it applies dropout to the sublayer output, adds the unmodified input, then normalizes.

$$
\operatorname{AddNorm}_F(u)=\operatorname{LN}\bigl(u+\operatorname{Dropout}(F(u))\bigr).
$$

The residual gives the sublayer a direct route to carry information forward inside the sum. The complete post-norm block still transforms that sum through LayerNorm. For each token row $$z$$ with $$d=d_{\text{model}}$$ features,

$$
\begin{aligned}
\mu &=\frac{1}{d}\sum_{\ell=1}^{d} z_\ell, &
\sigma^2 &=\frac{1}{d}\sum_{\ell=1}^{d}(z_\ell-\mu)^2,\\
\operatorname{LN}(z)_\ell
&=\gamma_\ell\frac{z_\ell-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_\ell.
\end{aligned}
$$

The learned $$\gamma$$ and $$\beta$$ restore feature-specific scale and offset. For a tensor shaped $$[B,n,d]$$, LayerNorm reduces over the last axis independently for each token. Batch normalization uses statistics across examples and may also aggregate across sequence positions depending on the layout. LayerNorm avoids sharing statistics across tokens, supports batch size one, and uses the same normalization rule at inference. Padding still needs attention and loss masks. Some later implementations place normalization before each sublayer. Use the paper’s post-norm order when reproducing the 2017 block. [Transformer paper, §3.1](https://arxiv.org/html/1706.03762#S3.SS1) · [Layer Normalization paper](https://arxiv.org/abs/1607.06450)

### Put the sublayers together

Let $$R(u,v)=\operatorname{LN}(u+\operatorname{Dropout}(v))$$, with independently learned LayerNorm parameters at each call site. One encoder layer maps $$X$$ to $$X'$$. There are six layers in the original stack, with distinct parameters.

$$
\begin{aligned}
U &= R(X,\operatorname{MHA}(X,X;M_{\mathrm{src}})),\\
X' &= R(U,\operatorname{FFN}(U)).
\end{aligned}
$$

Feed the final encoder state $$H$$ to every decoder layer. For decoder input state $$D$$,

$$
\begin{aligned}
U &= R(D,\operatorname{MHA}(D,D;M_{\mathrm{tgt}})),\\
C &= R(U,\operatorname{MHA}(U,H;M_{\mathrm{src}})),\\
D' &= R(C,\operatorname{FFN}(C)).
\end{aligned}
$$

The final decoder row $$d_t$$ is projected to one logit per vocabulary entry. In the paper, the source and target embedding tables and the pre-softmax weight matrix share weights. With embeddings stored as rows $$E\in\mathbb{R}^{\lvert\mathcal V\rvert\times d_{\text{model}}}$$, the tied output map is $$E^\top$$.

$$
\ell_t=d_t E^\top,\qquad
p_\theta(y_t=k\mid y_{<t},x)
=\operatorname{softmax}(\ell_t)_k.
$$

This softmax runs over **vocabulary entries**. The earlier softmax inside attention runs over **key positions**. The FFN’s width is an internal design parameter. The vocabulary projection is the separate operation whose output width is the vocabulary size. [Transformer paper, §§3.1 and 3.4](https://arxiv.org/html/1706.03762#S3.SS4)

## Training objective and optimization

### Teacher forcing, shifting, and masking

For a target *We are friends*, the decoder input is shifted right by one place. The gold labels include the end-of-sequence token.

| Position | Decoder input | Gold label | Visible decoder inputs |
| --- | --- | --- | --- |
| 1 | BOS | We | BOS |
| 2 | We | are | BOS, We |
| 3 | are | friends | BOS, We, are |
| 4 | friends | EOS | BOS, We, are, friends |

This is **teacher forcing**. Every target prefix comes from the known reference, so the training program can score all rows in one decoder pass. The shift places the answer for a row in a later input position. The causal mask prevents the row from reading that input. Both are necessary: if the labels were unshifted, the visible diagonal would expose the current answer. Cross-attention can still read the entire source because the source is known at both training and inference.

With unsmoothed targets, the token-level objective is the negative log-likelihood, averaged over non-padding targets. If $$\mathcal I$$ is the set of valid label positions,

$$
\mathcal L_{\mathrm{NLL}}=-\frac{1}{\lvert\mathcal I\rvert}
\sum_{t\in\mathcal I}\log p_\theta(y_t\mid y_{<t},x).
$$

[Transformer paper, §§3.1 and 5](https://arxiv.org/html/1706.03762#S5) · [Harvard NLP’s batch construction and training loop](https://nlp.seas.harvard.edu/annotated-transformer/#batches-and-masking)

### Label smoothing and dropout

A one-hot label encourages the model to assign all probability to one token. Label smoothing spreads a small amount of target probability across alternatives. The paper used $$\epsilon_{\mathrm{ls}}=0.1$$. A concrete convention used in the Harvard implementation assigns $$1-\epsilon_{\mathrm{ls}}$$ to the correct class, zero to padding, and distributes the remainder uniformly over the other classes.

$$
q_t(k)=
\begin{cases}
1-\epsilon_{\mathrm{ls}},& k=y_t,\\
0,& k=\mathrm{PAD},\\
\epsilon_{\mathrm{ls}}/(\lvert\mathcal V\rvert-2),& \text{otherwise}.
\end{cases}
$$

$$
\mathcal L_{\mathrm{smooth}}=
-\frac{1}{\lvert\mathcal I\rvert}\sum_{t\in\mathcal I}\sum_{k\in\mathcal V}
q_t(k)\log p_\theta(k\mid y_{<t},x).
$$

The implementation can minimize $$D_{\mathrm{KL}}(q_t\Vert p_t)$$ instead. It has the same gradients because the entropy of the fixed target distribution does not depend on model parameters. The paper reports that smoothing improved BLEU despite worsening perplexity. It also applies dropout to the embedding-plus-position sums and the output of every sublayer before the residual addition. The base dropout rate is 0.1. [Transformer paper, §5.4](https://arxiv.org/html/1706.03762#S5.SS4) · [Harvard NLP’s label smoothing code](https://nlp.seas.harvard.edu/annotated-transformer/#label-smoothing)

### Adam with warmup and inverse-square-root decay

The paper uses Adam with $$\beta_1=0.9$$, $$\beta_2=0.98$$, and $$\epsilon=10^{-9}$$. For gradient $$g_t$$ at optimizer step $$t$$, Adam maintains an exponential average of gradients and squared gradients, with element-wise operations.

$$
\begin{aligned}
m_t &= \beta_1m_{t-1}+(1-\beta_1)g_t,\\
v_t &= \beta_2v_{t-1}+(1-\beta_2)g_t^2,\\
\widehat m_t &= m_t/(1-\beta_1^t),\\
\widehat v_t &= v_t/(1-\beta_2^t),\\
\theta_{t+1}&=\theta_t-\eta_t\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.
\end{aligned}
$$

With warmup length $$w=4000$$, the paper sets the step size to

$$
\eta_t=d_{\text{model}}^{-1/2}\min(t^{-1/2},\;t w^{-3/2}).
$$

For $$t\le w$$, the second term is smaller and the rate grows linearly. At $$t=w$$ the terms meet. After that, the first term is smaller and the rate falls as $$1/\sqrt{t}$$. The width factor is part of the paper’s chosen schedule. For the base width of 512, the peak is about $$6.99\times10^{-4}$$. [Transformer paper, §5.3](https://arxiv.org/html/1706.03762#S5.SS3) · [Adam paper](https://arxiv.org/abs/1412.6980)

Xiong and colleagues later offered a reason for warmup in the original post-norm setup. Under their initialization analysis, expected parameter gradients near the output were large, so using a large learning rate immediately could produce unstable updates. Moving LayerNorm inside the residual branch changed those initial gradient scales in their analysis and reduced the need for warmup in their experiments. [Xiong et al., On Layer Normalization in the Transformer Architecture](https://proceedings.mlr.press/v119/xiong20b.html)

### Data and batching

The English–German training set contained about 4.5 million sentence pairs and used a shared vocabulary of roughly 37,000 byte-pair-encoded units. English–French used about 36 million sentence pairs and a 32,000 wordpiece vocabulary. Grouping sentence pairs by approximate length reduces padding, and counting tokens rather than sentences keeps the work per batch more comparable. The paper reports approximately 25,000 source and 25,000 target tokens per batch. The base model trained for 100,000 steps, about 12 hours on eight P100 GPUs. The big model ran for 300,000 steps, about 3.5 days. [Transformer paper, §§5.1–5.2](https://arxiv.org/html/1706.03762#S5.SS1)

In the BPE method cited for English–German, start from characters plus an end-of-word marker, count adjacent symbol pairs weighted by word frequency, and repeatedly merge the most frequent pair. More merges allow common strings to occupy fewer tokens and increase the vocabulary used by the embedding and output layers. Rare words can still be represented as sequences of smaller units. [Sennrich et al., §3.2](https://aclanthology.org/P16-1162/)

## How generation works

The encoder runs once for a given source. Start the decoder at BOS, compute a vocabulary distribution, extend the prefix, then repeat until EOS or a length limit. Greedy decoding keeps the highest-probability token at each step. Beam search maintains multiple candidate prefixes because a locally best token can lead to a worse complete sequence.

Patrick von Platen’s toy example makes the trade-off numerical. The locally preferred continuation has a first-step probability of $$0.5$$, then a second-step probability of $$0.4$$, giving $$0.20$$. The next-best first step starts at $$0.4$$ but reaches $$0.90$$ on its second step, giving $$0.36$$. A beam of width two can retain both prefixes long enough to find the better continuation in this example. [Hugging Face, How to generate text](https://huggingface.co/blog/how-to-generate#beam-search)

The unnormalized log score of a prefix is the sum of its token log-probabilities. As these are nonpositive, this tends to favor shorter sequences. The original experiments used beam size 4 and length penalty $$\alpha=0.6$$. The length normalization referenced by the paper is

$$
\operatorname{lp}(m)=\left(\frac{5+m}{6}\right)^\alpha,\qquad
\operatorname{score}(y\mid x)=
\frac{\sum_{t=1}^{m}\log p_\theta(y_t\mid y_{<t},x)}
{\operatorname{lp}(m)}.
$$

The cited GNMT method also describes a coverage term. The Transformer paper reports its beam size and length penalty. In an inference implementation, the causal structure lets a decoder cache past keys and values. Older states cannot depend on tokens generated later, so a step can compute the new query and reuse the cached prefix. Cross-attention keys and values can also be precomputed per layer from the fixed encoder output. Caching saves repeated projections while generation still makes one decision at a time. [Transformer paper, §6.1](https://arxiv.org/html/1706.03762#S6.SS1) · [Wu et al., length normalization](https://arxiv.org/abs/1609.08144) · [Hugging Face, how KV caching works](https://huggingface.co/docs/transformers/main/cache_explanation)

For a hands-on comparison, Georgia Tech’s decoder-only GPT-2 explorer lets you hold the prompt fixed and change the sampling temperature. A temperature $$T$$ changes the next-token distribution to $$\operatorname{softmax}(\ell/T)$$. Lowering $$T$$ sharpens the distribution over vocabulary tokens. This is a separate operation from scaling attention scores by $$\sqrt{d_k}$$ inside the network. [Georgia Tech, Transformer Explainer](https://poloclub.github.io/transformer-explainer/)

## What self-attention costs

For a sequence of length $$n$$ and total head width $$d$$, forming the scores and mixing the values takes $$O(n^2d)$$. Dense projections add $$O(nd^2)$$ in a full attention sublayer. The position-wise FFN adds $$O(ndd_{\mathrm{ff}})$$. A straightforward implementation stores $$O(hn^2)$$ score or weight entries. Cross-attention with $$m$$ target queries and $$n$$ source keys has $$mn$$ entries per head. These costs explain why short paths and strong training parallelism can coexist with a long-context bottleneck.

The paper’s Table 1 compares the main position-mixing operation. Its sequential depth is about dependencies between positions **within a layer**. It does not count the stacked model layers or autoregressive output steps.

| Operation | Work per layer | Sequential operations | Maximum path |
| --- | --- | --- | --- |
| Dense self-attention | $$O(n^2d)$$ | $$O(1)$$ | $$O(1)$$ |
| Recurrence | $$O(nd^2)$$ | $$O(n)$$ | $$O(n)$$ |
| Width-$$k$$ convolution as in Table 1 | $$O(knd^2)$$ | $$O(1)$$ | $$O(\log_k n)$$ with dilation |
| Local attention over $$r$$ positions | $$O(rnd)$$ | $$O(1)$$ | $$O(n/r)$$ |

Dense self-attention trades square growth in the number of token pairs for a one-hop connection between any two source positions. Restricting the neighborhood reduces work per layer, while information from distant positions may need more layers to travel. Sequence length, width, kernel implementation, and hardware all affect wall-clock time. [Transformer paper, §4 and Table 1](https://arxiv.org/html/1706.03762#S4)

FlashAttention shows why counting multiplications tells only part of the performance story. Its kernel reads blocks of queries, keys, and values, maintains the row maximum and softmax normalization as it processes each block, and updates the partial weighted sum. When a later block raises the maximum, it rescales the earlier sum into the new scale. This computes the same dense attention in exact arithmetic while avoiding writing the full score matrix to high-bandwidth memory. The number of query–key pairs is still quadratic. [Dao et al., FlashAttention](https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract.html)

## What the experiments established

**Translation.** On WMT 2014 English–German, the base model scored 27.3 BLEU and the big model scored 28.4. The strongest prior result shown in Table 2 was 26.36. The paper’s training FLOPs are estimates based on hardware throughput and elapsed time. For English–French, the abstract and Table 2 report 41.8 for Transformer Big, while the prose in §6.1 reports 41.0. [Transformer paper, §6.1 and Table 2](https://arxiv.org/html/1706.03762#S6.SS1)

BLEU measures overlap with reference translations at the corpus level. Let $$p_n$$ be the modified precision for $$n$$-grams. Clipping the matching counts to reference counts prevents a repeated phrase from earning repeated credit without support in the references. For candidate length $$c$$ and effective reference length $$r$$, the brevity penalty discounts outputs that are too short. Standard BLEU typically uses $$N=4$$ and equal weights $$w_n=1/N$$.

$$
\begin{aligned}
\operatorname{BP}&=\exp\bigl(\min(0,1-r/c)\bigr),\\
\operatorname{BLEU}&=\operatorname{BP}
\exp\left(\sum_{n=1}^{N} w_n\log p_n\right).
\end{aligned}
$$

BLEU is typically reported on a 0–100 scale. Per-token perplexity $$\exp(\mathcal L_{\mathrm{NLL}})$$ measures the probability assigned to held-out reference tokens. Comparing perplexities requires the same tokenization and evaluation convention. [Original BLEU paper](https://aclanthology.org/P02-1040/) · [Transformer paper, Table 3](https://arxiv.org/html/1706.03762#S6.SS2)

**Ablations.** These were measured on English–German **newstest2013**, the development set. The base configuration scored 25.8 BLEU. With total head width held fixed, one head gave 24.9, four gave 25.5, sixteen gave 25.8, and thirty-two gave 25.4. Narrowing the keys at fixed head count also hurt in the reported runs. Removing dropout gave 24.6. Learned positions gave 25.7 versus 25.8 for sinusoids. These measurements motivate the design and show that head count and per-head dimensionality trade off. They reflect the reported training setup. [Transformer paper, §6.2 and Table 3](https://arxiv.org/html/1706.03762#S6.SS2)

**Constituency parsing.** The authors trained a four-layer, 1024-wide Transformer to generate structured parse sequences. On WSJ Section 23 it achieved 91.3 F1 with WSJ-only training and 92.7 with additional semi-supervised data. The experiment tested whether the encoder–decoder could learn an output structure substantially different from translation. [Transformer paper, §6.3 and Table 4](https://arxiv.org/html/1706.03762#S6.SS3)

## Further reading

### History and the original model

- **Check the design and experiments.** Read §3 for the architecture, §4 for the cost comparison, and Table 3 for the ablations. [Vaswani et al., Attention Is All You Need](https://arxiv.org/html/1706.03762)
- **See what the authors highlighted in 2017.** The release post includes a visualization of one encoder head linking a pronoun to its surrounding context in a trained translation model. [Google Research, Transformer](https://research.google/blog/transformer-a-novel-neural-network-architecture-for-language-understanding/)
- **Read the original translation alignment model.** Bahdanau, Cho, and Bengio define a different context vector for each output position using a learned alignment function over recurrent encoder states. [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473)
- **Trace attention back to translation.** Lilian Weng works through the recurrent encoder–decoder bottleneck, additive scoring, and subsequent attention variants. [Lil’Log, Attention? Attention!](https://lilianweng.github.io/posts/2018-06-24-attention/)

### Visual and mathematical explanations

- **Start with the model visually.** Jay Alammar walks through the query, key, and value projections and shows how the encoder supplies context to the decoder. [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- **Watch a single token acquire context.** Grant Sanderson traces attention from token embeddings through score patterns and value updates, with a video and a written walkthrough. [3Blue1Brown, Attention in transformers](https://www.3blue1brown.com/lessons/attention/)
- **Build up the architecture from first principles.** The Stanford lecture notes motivate the move from recurrent networks and derive a minimal attention-based model before introducing the full block. [Stanford CS224N, Self-Attention & Transformers](https://web.stanford.edu/class/cs224n/readings/cs224n-self-attention-transformers-2023_draft.pdf#page=1)
- **Work through positional encodings.** This textbook chapter plots the sine and cosine channels, derives the relative-offset identity, and ends with exercises. [Dive into Deep Learning, Self-Attention and Positional Encoding](https://classic.d2l.ai/chapter_attention-mechanisms/self-attention-and-positional-encoding.html)
- **Understand the stable softmax formula.** Nick Higham shows how subtracting the maximum avoids overflow and how softmax arises as the gradient of log-sum-exp. [What Is the Softmax Function?](https://nhigham.com/2021/01/12/what-is-the-softmax-function/)
- **Explore real attention patterns.** Change the prompt and inspect next-token predictions and the operations inside a live decoder-only GPT-2 model. [Georgia Tech, Transformer Explainer](https://poloclub.github.io/transformer-explainer/)
- **Inspect individual heads across layers.** Jesse Vig’s tool offers views at the level of the whole model, individual attention heads, and individual query and key features. [BertViz](https://github.com/jessevig/bertviz)

### Implementation

- **Follow a runnable encoder–decoder implementation.** The Harvard NLP notebook connects masking, multi-head attention, and label smoothing to PyTorch code. Compare its normalization order with the 2017 architecture when reproducing the paper. [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)
- **Follow the tensor operations line by line.** Peter Bloem builds attention from batched matrix multiplication, then shows how to reshape and combine multiple heads. [Transformers from scratch](https://peterbloem.nl/blog/transformers)
- **Implement a causal attention layer yourself.** This lab provides shape annotations, partially implemented PyTorch modules, and tests to check your implementation. It builds a GPT-style decoder block. [VU NLP, Transformer from Scratch](https://cltl.github.io/vunlp_tutorials/nlp_transformer_tutorials/NLP_Lab2_Building_Transformers.html)
- **Run the calculations on small tensors.** Sebastian Raschka’s notebook progresses from a toy attention calculation to trainable projections, masking, and a multi-head implementation. [Build a Large Language Model From Scratch, chapter 3 notebook](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch03/01_main-chapter-code/ch03.ipynb)
- **Check the framework API before wiring up masks.** The PyTorch reference documents mask polarity, the scale factor, dropout, and supported attention implementations. [PyTorch, scaled dot-product attention](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html)

### Training, translation, and decoding

- **See how subword tokenization handles rare words.** Sennrich, Haddow, and Birch adapt byte-pair encoding into a learned sequence of subword merges for machine translation. [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/)
- **Read the derivation of LayerNorm.** Ba, Kiros, and Hinton explain the normalization axes, the learned gain and bias, and why the same computation applies during training and inference. [Layer Normalization](https://arxiv.org/abs/1607.06450)
- **Connect normalization order to warmup.** Xiong and colleagues study how placing normalization before or after the residual addition changes initialization-time gradients and the role of learning-rate warmup. [On Layer Normalization in the Transformer Architecture](https://proceedings.mlr.press/v119/xiong20b.html)
- **Check Adam’s update rule.** Algorithm 1 gives the moving averages and bias corrections that the Transformer combines with its own learning-rate schedule. [Adam](https://arxiv.org/abs/1412.6980)
- **Understand what translation BLEU measures.** The original paper derives modified n-gram precision and explains how the brevity penalty discourages short outputs. [BLEU: A Method for Automatic Evaluation of Machine Translation](https://aclanthology.org/P02-1040/)
- **Compare decoding strategies with examples.** Patrick von Platen walks through greedy decoding, beam search, and top-k and top-p sampling. [Hugging Face, How to generate text](https://huggingface.co/blog/how-to-generate)

### Inference efficiency and interpretability

- **Go deeper on what an attention head learns.** This interpretability analysis separates the query–key circuit that decides where to read from the output–value circuit that decides what information gets written. [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- **Trace KV caching at inference.** The implementation guide explains which tensors are reused as each generated token extends the prefix. [Hugging Face, How caching works](https://huggingface.co/docs/transformers/main/cache_explanation)
- **See how exact attention can use less GPU memory traffic.** Dao and colleagues show how tiling and blockwise softmax compute the same attention operation while avoiding materializing the full score matrix in high-bandwidth memory. [FlashAttention](https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract.html)
