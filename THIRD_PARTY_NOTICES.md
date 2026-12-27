# Third-party notices

MemDist's original source is licensed under Apache-2.0, as set out in the root
`LICENSE`. This file records bundled third-party material and externally
installed benchmark environments, which retain their respective terms.

## ALFWorld

`python/memdist/benchmarks/alfworld/environment/config.yaml` is adapted from ALFWorld's
`configs/config_tw.yaml` for path-explicit installation through
`$ALFWORLD_DATA`. ALFWorld code, game data, TextWorld and Fast Downward are not
vendored here; they are installed separately and remain governed by their
upstream licenses.

The upstream MIT license is reproduced at
`python/memdist/benchmarks/alfworld/environment/LICENSE`.

Upstream project: <https://github.com/alfworld/alfworld>

## Princeton WebShop

The text-only WebShop simulator subset under
`python/memdist/benchmarks/webshop/environment/vendor/` is distributed under Princeton
WebShop's MIT license. The full license text and modification notes are in
`python/memdist/benchmarks/webshop/environment/vendor/WebShop-LICENSE.md` and that directory's
`README.md`.

Upstream project: <https://github.com/princeton-nlp/WebShop>

## Embedded MemRL framework

The framework implementation under `python/memrl/` was imported from the
project's reviewed MemRL source baseline so the delivered wheel has no sibling
repository dependency. Its existing Apache-2.0 license text is preserved at
`python/memrl/LICENSE`.

## ScienceWorld

The ScienceWorld Python package and simulator JAR are installed separately.
They retain their upstream terms. The committed ScienceWorld selection file
contains task identifiers, variation numbers, and the experiment's split/order.
It contains no simulator binaries or episode solutions.

Upstream project <https://github.com/allenai/ScienceWorld>

## Zapier AutomationBench

Install the external AutomationBench 1.0.6 simulator and its dependencies from
the upstream checkout at `4a8e1061254004d9dac807054eed33fad7d1ff14`. Zapier's
original contributions are under the MIT License as scoped in the upstream
license file. MemDist includes the local worker adapter and a split manifest
containing public task identifiers and split metadata. The simulator code,
task payloads, and grading rubrics are obtained from upstream.
[AutomationBench source](https://github.com/zapier/AutomationBench/tree/4a8e1061254004d9dac807054eed33fad7d1ff14),
[AutomationBench license](https://github.com/zapier/AutomationBench/blob/4a8e1061254004d9dac807054eed33fad7d1ff14/LICENSE)
