# Open Paper Lab

My notes on machine learning papers, with code and experiments that put their ideas into practice. [Curated reading list](https://docs.google.com/spreadsheets/d/1eW0FaQCaDBMA0EdtxEmThL5QZTU4R348UXWxSnchXX8/edit?usp=sharing)

## Research notes

[Read the notes on GitHub Pages](https://yashkhairnar.github.io/open-paper-lab/).

The site uses [al-folio](https://github.com/alshedivat/al-folio) with automatic dark mode, search, mathematical typesetting, and a left-hand table of contents on every published note.

To publish a note, add a Markdown file under `docs/_notes/` with `title`, `summary`, and `description` in the YAML front matter. Add `published: false` while a note is still a placeholder. The deployment workflow builds the site when the commit reaches `main`.

Because al-folio uses custom Jekyll plugins, GitHub Pages must use the `gh-pages` branch produced by the `Deploy notes` workflow rather than building the `docs/` folder directly.

## Implementations and experiments

| Project | What's inside |
| --- | --- |
| [Attention Is All You Need](./Attention%20is%20all%20you%20need/) | An implementation and visualization of sinusoidal positional encoding. |
| [LoRA](./LoRA/) | GPT-2 fine-tuning for sentiment-conditioned text generation on IMDb reviews. |
| [Neural machine translation](./Neural%20Machine%20Translation/) | An English-to-Marathi sequence-to-sequence model with additive attention, training notebooks, and an interactive demo. |
| [RNN vs. LSTM](./RNN_LSTM/) | Speech Commands experiments comparing vanilla RNNs, layer-normalized RNNs, and LSTMs. |
| [SimCLR](./simCLR/) | Contrastive learning on CIFAR-10 with a ResNet-18 encoder and visualizations of the learned representations. |
| [The Coffee Automaton](./Quantifying%20the%20Rise%20and%20Fall%20of%20Complexity%20in%20Closed%20Systems%3A%20The%20Coffee%20Automaton/) | A simulation that tracks how complexity changes as the system evolves. |
| [GSoC experiments](./GSOC_tasks/) | [Graph neural networks for quark–gluon jet classification](./GSOC_tasks/GNN/) and [variational autoencoders for jet calorimetry reconstruction](./GSOC_tasks/VAE/). |

## Papers in this repo

- [Grokking](./Grokking/2201.02177v1.pdf)
- [Keeping the Neural Networks Simple by Minimizing the Description Length of the Weights](./Keeping%20the%20NN%20simple%20by%20minimizing%20the%20description%20length%20of%20the%20weights/colt93.pdf)
- [Neural Turing Machines](./Neural%20Turing%20Machines/1410.5401v2.pdf)
- [Pointer Networks](./Pointer%20Networks/1506.03134v2-2.pdf)
- [Scaling Laws for Neural Language Models](./Scaling%20Laws/2001.08361v1.pdf)
- [Training Compute-Optimal Large Language Models](./Scaling%20Laws/2203.15556v1.pdf)
