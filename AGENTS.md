# Research notes

Follow this workflow when creating or substantially revising notes in `docs/_notes/`.

1. Research the topic before drafting. Review at least 20 distinct online resources per note, aiming for 20–30. Start with the paper or other primary source, then search separately for each major concept across blogs, textbooks, implementation walkthroughs, lectures, and interactive examples. Follow references from strong sources. Keep resources that explain distinct ideas and cross-check technical claims against primary sources.
2. Start each note with a vertical, linked table of contents. In Jekyll notes, place the following block after the opening paragraph so Kramdown can generate links from the section headings.

   ```markdown
   <nav class="note-toc" aria-label="Table of contents" markdown="1">
   **On this page**

   1. Contents
   {:toc}
   </nav>
   ```

3. Write a technical walkthrough. Explain what each mechanism does, why it is designed that way, and how to follow the math. Define notation, include the important formulas and assumptions, and use derivations, tensor shapes, and worked examples where they clarify the topic.
4. Search for figures by the exact concept or step readers need to understand. Compare candidates from online explainers, textbooks, and papers. Prefer a clear before-and-after, a worked example, or a real model output the reader can trace. Check the diagram’s labels, direction, and numbers against the explanation, and check that its key details are legible on a narrow screen or in a linked full-size view. Place it beside the relevant passage and use the caption to tell readers what to look at. Credit the creator and original page, follow the source license, and link out when reuse terms are unclear.
5. Cite each source where its claim, derivation, example, or figure appears. Identify your own worked examples and any adaptations. End with a **Further reading** section with at least 20 distinct links, grouped by purpose, and say what each one helps the reader understand.
