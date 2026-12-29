# MemDist project page

Open [index.html](index.html) in a modern browser. The page works from disk or a static host. English is the default. Select 中文 in the header or open [index.html?lang=zh](index.html?lang=zh). The abstract, theory, results, project guide and handbook are available in both languages. The paper, its original figures, source files and linked README files retain their original language.

## Contents

- [MemDist.pdf](MemDist.pdf) is the manuscript used for this page. The [research landscape](assets/landscape.svg) and [method diagram](assets/method.svg) are vector exports of Figures 2 and 3 on pages 2 and 5.
- [results.js](results.js) contains Table 1 on page 9, restricted to Test SR, its evaluation standard deviation, and GPU-hours. The four-task averages and total costs use the printed values. The radial plot in [figures.js](figures.js) normalizes each group to MemDist as in Figure 1. Its labels show absolute percentages.
- The homepage compares training costs in GPU-hours. It opens on the 9B totals for all four benchmarks. Each bar uses the same linear scale within the selected comparison, with the longest bar indicating the highest cost. Multiples are relative to MemDist. Hover over or focus a sector to preview a result, and select it to keep that comparison. Select the same sector again or choose the total to return to all four benchmarks.
- [research.js](research.js) contains the English abstract and Chinese translation, the linked selection and transfer example, and the expandable guide to Appendices A.1–A.5. Both sliders set the same attempt limit. Proposition 3.1 reweights the teacher probabilities on page 20. Theorem 3.2 uses this mean to illustrate three hypothetical transfer gaps. The corresponding student returns are illustrative and separate from the measured training curves.
- [trajectories.js](trajectories.js) contains the Figure 5 data for 12 settings. Each round measures the Valid SR gain in percentage points over that run’s initial parent. Round 0 is the common origin. The orange line tracks the retained student, and a dashed segment carries the model forward. A missing student is unobserved. An open square represents an evaluated but rejected student. The standard deviations use three paired evaluation runs.
- [animation.js](animation.js) plays the measured rounds, including different stopping rounds by benchmark. The page respects the browser’s reduced-motion setting and supports manual playback and scrubbing. The 30 of 38 comparison is conditional on accepted updates. The result table uses Test SR and computes relative costs from the printed GPU-hours.
- [main.js](main.js) contains both languages, paper links and the command examples. [reader.js](reader.js) displays the linked files without a backend. Commands are only displayed and copied.
- [guides.js](guides.js) renders the searchable handbook. Start with [the algorithm](index.html#docs/algorithm) or [the profiles](index.html#docs/paper-recipes). A section URL such as [results and cost](index.html?lang=zh#docs/reproduction/results-and-cost) works offline in both languages. Local source and profile links open in the file reader.
- The bundled fonts are distributed under the [DM Sans](assets/dm-sans-LICENSE.txt) and [Source Serif 4](assets/source-serif-4-LICENSE.txt) licenses.

## Preview and deployment

Open `index.html` directly or run `python -m http.server 8000 --bind 127.0.0.1 --directory website` from the repository root.
On the hosted site, **Read paper** opens arXiv. When opened from disk, it opens the bundled PDF. Links to specific pages always use the bundled PDF. Source links open the bundled files in the reader. Opening a source link in another tab takes you to [the repository](https://github.com/ssttzhang/MemDist).

[English](https://ssttzhang.github.io/MemDist/) · [中文](https://ssttzhang.github.io/MemDist/?lang=zh) · [Paper (arXiv:2612.44208)](https://arxiv.org/abs/2612.44208)

To publish an update, run **Deploy project page** from the Actions tab on `main`. The workflow runs only when started manually. It publishes the paper, static assets and source excerpts in `library.js`.

## Page views

The live footer shows cumulative page views and estimated unique visitors for `/MemDist/` via [Busuanzi](https://busuanzi.9420.ltd/). Each page load, including a reload, counts once. Both languages share one counter. Changing languages or navigating within the page adds no views. Local and offline copies skip the request.

The browser sends the canonical project URL to `bsz.iirose.cn` without cookies, query parameters, fragments or a referrer. The service sees the IP address and user agent and uses them to estimate visitor counts. The site stores no visitor ID. If the request fails, the footer hides the counts.

Read the totals without adding a view with the following command. Use `page_pv` and `page_uv` for this project.

```sh
curl -fsS -H 'x-bsz-referer: https://ssttzhang.github.io/MemDist/' https://bsz.iirose.cn/api
```

## Refresh the reader

The generated library.js is included for offline use. After editing the repository, run the following from the repository root in a development environment. The build uses Python 3.10 or newer and MarkdownIt. The English handbook comes from the eight files in the repository docs directory and the configuration index. Keep [the Chinese versions](docs-zh/) in the same heading order as the English files. Their links use the same relative paths as the English originals. The configuration index is translated in docs-zh/configuration.md.

```sh
python -m pip install markdown-it-py
python website/build.py
```

To create a single offline HTML including the PDF, use the following command. Omit the language option to start in English.

```sh
python website/build.py --single ../MemDist-homepage.html --lang zh
```

When updating the manuscript, check the figure, table values, headline statistics, citation details and PDF page numbers in the page source. When moving functions, update the source line links in main.js.
