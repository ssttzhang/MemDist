# MemDist project page

Open [index.html](index.html) in a modern browser. The page works from disk or a static host. English is the default. Select 中文 in the header or open [index.html?lang=zh](index.html?lang=zh). The abstract, theory, results, project guide and handbook are available in both languages. The paper, its original figures, source files and linked README files retain their original language.

## Contents

- [MemDist.pdf](MemDist.pdf) is the manuscript used for this page. The [research landscape](assets/landscape.svg) and [method diagram](assets/method.svg) are vector exports of Figures 2 and 3 on pages 2 and 5.
- [results.js](results.js) contains Table 1 on page 9, restricted to Test SR, its evaluation standard deviation, and GPU-hours. The four-task averages and total costs use the printed values. The plot in [figures.js](figures.js) normalizes each group to MemDist as in Figure 1. Its labels show absolute percentages.
- [research.js](research.js) contains the English abstract and Chinese translation, the linked selection and transfer example, and the expandable guide to Appendices A.1–A.5. Both sliders set the same attempt limit. Proposition 3.1 reweights the teacher probabilities on page 20. Theorem 3.2 uses this mean to illustrate three hypothetical transfer gaps. The corresponding student returns are illustrative and separate from the measured training curves.
- [trajectories.js](trajectories.js) contains the Figure 5 data for 12 settings. Each round measures the Valid SR gain in percentage points over that run’s initial parent. Round 0 is the common origin. The orange line tracks the retained student, and a dashed segment carries the model forward. A missing student is unobserved. An open square represents an evaluated but rejected student. The standard deviations use three paired evaluation runs.
- [animation.js](animation.js) plays the measured rounds, including different stopping rounds by benchmark. The page respects the browser’s reduced-motion setting and supports manual playback and scrubbing. The 30 of 38 comparison is conditional on accepted updates. The result table uses Test SR and computes relative costs from the printed GPU-hours.
- [main.js](main.js) contains both languages, paper links and the command examples. [reader.js](reader.js) displays the linked files without a backend. Commands are only displayed and copied.
- [guides.js](guides.js) renders the searchable handbook. Start with [the algorithm](index.html#docs/algorithm) or [the profiles](index.html#docs/paper-recipes). A section URL such as [results and cost](index.html?lang=zh#docs/reproduction/results-and-cost) works offline in both languages. Local source and profile links open in the file reader.
- The bundled fonts are distributed under the [DM Sans](assets/dm-sans-LICENSE.txt) and [Source Serif 4](assets/source-serif-4-LICENSE.txt) licenses.

## Preview and deployment

Open `index.html` directly or run `python -m http.server 8000 --bind 127.0.0.1 --directory website` from the repository root.
The paper and figures use relative paths. Source links open the bundled files in the reader. Opening a source link in another tab takes you to [the repository](https://github.com/ssttzhang/MemDist).

The GitHub Pages workflow runs only when started manually. Pushing a commit does not publish the site. Once the manuscript and source are ready for publication, select **GitHub Actions** in **Settings → Pages**, then run **Deploy project page** from the Actions tab on `main`. The deployment includes the paper and the source excerpts in `library.js`. The default project URL after deployment is `https://ssttzhang.github.io/MemDist/`.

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
