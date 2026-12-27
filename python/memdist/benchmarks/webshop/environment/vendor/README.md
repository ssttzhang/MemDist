# Vendored Princeton WebShop subset

This directory contains the text-only simulator subset of
[Princeton NLP WebShop](https://github.com/princeton-nlp/WebShop), distributed
under the MIT license reproduced in `WebShop-LICENSE.md`.

The files were imported from the WebShop tree carried by the SEED environment
at commit `f922b034e3ce947988187fc56a0c34f4778a5da2`. Only the simulator, reward,
HTML-to-text conversion, and HTML templates needed by MemDist's formal
`plain_thought_action_v1` protocol are included. The Selenium browser app,
baseline agents, training runners, SEED XML projection, model files, and data
are intentionally excluded.

Local modifications are limited to package-relative imports and explicit data
and Lucene-index path injection. Those changes remove the runtime dependency
on a SEED checkout without changing observation, action, or reward logic.
