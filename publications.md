---
layout: default
permalink: /publications/
title: Publications and Presentations
heading: Publications
nav: publications
eyebrow: Research output
lead: Journal articles, conference proceedings, and presentations on geometric and functional data learning, product qualification, and process monitoring.
---

<div class="btn-row btn-row--spaced">
  <a class="btn btn--primary btn--sm" href="{{ site.google_scholar }}" target="_blank" rel="noopener">{% include icon.html name="scholar" %}Google Scholar</a>
  <a class="btn btn--ghost btn--sm" href="{{ site.cv_link | prepend: '/' | relative_url }}" target="_blank" rel="noopener">{% include icon.html name="cv" %}CV</a>
</div>

<ul class="toc" aria-label="On this page">
  <li><a href="#journals">Refereed journals ({{ site.data.publications.main | size }})</a></li>
  <li><a href="#proceedings">Conference proceedings ({{ site.data.conference.main | size }})</a></li>
  <li><a href="#presentations">Presentations</a></li>
</ul>

<h2 id="journals">Refereed Journals and Transactions</h2>
{% include publications.md %}

<h2 id="proceedings">Proceedings</h2>
{% include conference.md %}

<h2 id="presentations">Conference Presentations</h2>
{% capture pres %}{% include presentations.md %}{% endcapture %}
{{ pres | markdownify }}
