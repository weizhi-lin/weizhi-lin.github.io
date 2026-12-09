---
layout: default
title: About
permalink: /about/
nav: about
eyebrow: About
heading: About Weizhi Lin
mathjax: true
---

<div class="about-card">
  <img src="{{ '/assets/img/web/portrait.jpg' | relative_url }}" alt="Portrait of Weizhi Lin" width="714" height="1000">
  <div markdown="1">

Dr. Weizhi Lin is a tenure-track Assistant Professor in the [Department of Industrial and Systems Engineering](https://www.sjsu.edu/ise/) at San José State University. She received her Ph.D. in Industrial and Systems Engineering from the [University of Southern California](https://ise.usc.edu/) in 2025, under the supervision of [Prof. Qiang Huang](https://huanglab.usc.edu/). Her research focuses on domain-informed statistical and machine-learning methods for geometric and functional data, including 3D shapes, spatial fields, and sensing signals. She develops manifold-based methods that account for heterogeneity and support individualized prediction from small samples. Her work supports process monitoring, quality control, and digital twin development, with applications in high-mix, low-volume manufacturing, personalized healthcare, robotics and embodied AI, and environmental sensing.

<ul class="contact-list">
  <li><strong>{{ site.position }}</strong>, {{ site.subaffiliation }}</li>
  <li>{{ site.affiliation }}</li>
</ul>

{% include social.html %}

  </div>
</div>

<ul class="toc toc--spaced" aria-label="On this page">
  <li><a href="#education">Education</a></li>
  <li><a href="#honors">Honors</a></li>
  <li><a href="#software">Software &amp; patents</a></li>
</ul>

{% include bio.md %}

## Honors {#honors}

{% include honors.md %}

## Software and Patents {#software}

{% include software.md %}
