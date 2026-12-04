---
title: "Writing a note"
summary: "A quick guide to adding and editing Markdown notes."
---

## Add a note

Choose **New note on GitHub** on the homepage. Give the file a unique name such as `attention-is-all-you-need.md`, fill in the title and summary, then write your note in Markdown. Commit the file to `main`, or merge the pull request GitHub creates. The note appears on the homepage after GitHub Pages rebuilds the site.

You can also create the file locally in `docs/_notes/`. Use this format:

```markdown
---
title: "Attention Is All You Need"
summary: "Notes on self-attention and positional encoding."
---

## Main idea

Write a few sentences about the paper here.
```

## Edit an existing note

Open the note and choose **Edit on GitHub**, or edit its Markdown file in `docs/_notes/` locally. The filename determines the note’s URL, so keep it the same when you want existing links to keep working.
