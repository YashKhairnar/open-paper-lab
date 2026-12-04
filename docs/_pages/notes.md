---
layout: page
title: Research Notes
permalink: /
description: Paper architectures and ideas, worked through from first principles.
nav: false
_styles: |
  .notes-intro {
    max-width: 44rem;
    margin-bottom: 2.5rem;
    color: var(--global-text-color-light);
    font-size: 1.08rem;
  }
  .notes-list {
    margin: 0;
    padding: 0;
    list-style: none;
    border-top: 1px solid var(--global-divider-color);
  }
  .notes-list li {
    padding: 1.35rem 0;
    border-bottom: 1px solid var(--global-divider-color);
  }
  .notes-list h2 {
    margin: 0 0 0.35rem;
    font-size: 1.3rem;
    font-weight: 500;
  }
  .notes-list p {
    max-width: 46rem;
    margin: 0;
    color: var(--global-text-color-light);
  }
---

<p class="notes-intro">
  Long-form notes that focus on the mathematics, design choices, implementation details, and the reasoning behind each mechanism.
</p>

{% assign notes = site.notes | where_exp: "note", "note.published != false" | sort_natural: "title" %}
{% if notes.size > 0 %}
<ul class="notes-list">
  {% for note in notes %}
  <li>
    <h2><a href="{{ note.url | relative_url }}">{{ note.title | escape }}</a></h2>
    {% if note.summary %}<p>{{ note.summary | escape }}</p>{% endif %}
  </li>
  {% endfor %}
</ul>
{% else %}
<p>No notes have been published yet.</p>
{% endif %}
