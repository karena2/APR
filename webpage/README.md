# Project page of Agent Phase Retrieval

Static page built from the [Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template)
(commit `d38af1c`, September 2025). Open `index.html` in a browser to see it; no build step is needed.

## What is in the folder

| Path | Content |
|---|---|
| `index.html` | The page: title and authors, overview figure, abstract, video, method, results, real data, theory, BibTeX |
| `static/css/index.css`, `static/js/` | The template's files. Only change: `index.js` no longer fails when the "More Works" menu is absent |
| `static/css/apr.css` | Additions of this page: figures with captions, the video, tables, cards |
| `static/images/` | Web versions of the paper's figures, the poster of the video, the social preview and the favicon |
| `static/videos/agent_phase_retrieval.mp4` | The explainer video (1920 x 1080, 5 min 14 s, no audio, 19 MB) |
| `tools/make_images.py` | Makes `static/images/` from the PDF figures of the manuscript |
| `tools/make_video.py` | Makes the web copy of the video and its poster from the rendered video |
| `.nojekyll` | Tells GitHub Pages to serve the files as they are |

Blocks of the template that the page does not use (teaser video, image and video carousels, YouTube video, poster,
"More Works" menu) can be copied from the template's `index.html` if they are needed later.

## To complete before it is public

Search `index.html` for `TODO`:

1. **Paper link.** The `Paper` button is commented out because the manuscript is under review. Set its address (arXiv,
   journal, or a PDF in `static/pdfs/`) and uncomment it.
2. **Author links.** The names are plain text; add personal pages if wanted.
3. **Status line and BibTeX.** They say "Preprint, under review"; replace them when the paper is accepted.
4. **Address of the page.** The meta tags and the BibTeX entry use `https://karena2.github.io/Agentic-Nonlinear/`, the
   address GitHub Pages gives to this repository. Change it in `index.html` if the page is hosted elsewhere. The
   manuscript cites the same address at the end of its abstract.

## Updating the figures

```
python tools/make_images.py --figures PATH/TO/Figures
```

`Figures` is the folder of the manuscript with `proposed_method.pdf`, `results_general.pdf`, `visual_results.pdf`,
`magnitude_best_iterate.pdf` and `actions_test_600.pdf`. The numbers in the two tables of the page are typed in
`index.html` (from Tables 2 and 4 of the paper) and must be updated by hand if those tables change.

Figure captions describe what is shown; results are discussed in the text of the page.

## Updating the video

The video is rendered with Manim; its sources are kept with the manuscript, outside this repository. After rendering it
again:

```
python tools/make_video.py --video PATH/TO/agent_phase_retrieval.mp4      (needs PyAV and Pillow)
```

copies it to `static/videos/` with its index at the beginning of the file, so that a browser starts playing before the
download ends, and writes the poster `static/images/video_poster.jpg` (`--poster-time SECONDS` chooses the frame).
The page embeds the file itself, without an external player; to use YouTube instead, replace the `<video>` element of
the section "Video overview" by the YouTube block of the template.

## Publishing with GitHub Pages

The page is only a folder of the repository until GitHub Pages serves it. Two ways:

**A. A `gh-pages` branch that holds only the page** (keeps `docs/` and the code branches untouched). From a branch
that contains `webpage/`:

```
git subtree push --prefix webpage origin gh-pages
```

Then, on GitHub: Settings, Pages, "Deploy from a branch", branch `gh-pages`, folder `/ (root)`. Repeat the
`git subtree push` after each change of the page.

**B. A GitHub Actions workflow** that uploads `webpage/` on every push (Settings, Pages, source "GitHub Actions"),
with the standard `actions/upload-pages-artifact` and `actions/deploy-pages` steps and `path: webpage`.

Either way the address is `https://karena2.github.io/Agentic-Nonlinear/`.

## Licence

The template is under Creative Commons Attribution-ShareAlike 4.0, and asks for the link in the footer, which the page
keeps.
