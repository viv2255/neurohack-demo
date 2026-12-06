# sparse-st-decoder

Demo site for our NeuroHack 2026 project: a CNN + Transformer classifier that decodes attempted handwritten letters from 192-channel motor cortex recordings, with a learnable sparse channel mask.

Alex Bowari, Vivan Chalasani · University of Illinois Urbana-Champaign

## Results

| Metric | Value |
|---|---|
| Test accuracy | 86.54% (572 trials) |
| Test loss | 0.5896 |
| Validation accuracy at checkpoint (epoch 89, lowest val loss) | 89.51% |
| Chance | 3.85% (1/26) |
| Trainable parameters | 361,819 |
| Split train / val / test | 1898 / 572 / 572 |

## Site structure

```
index.html          page
style.css           styles
app.js              heatmap, channel trace, inference animation, stage walkthrough, training chart
data/trials.js      five test trials (192 ch × 201 bins) + recorded predictions, notebook trial for "a"
data/training.js    per-epoch train/val accuracy and loss (100 epochs)
```

No build step. Open `index.html` locally, or serve with GitHub Pages:
Settings → Pages → Source: Deploy from a branch → `main` / `(root)`.

## Data provenance

- Dataset: Willett, F. R. et al. "High-performance brain-to-text communication via handwriting." *Nature* 593, 249–254 (2021). Dryad doi:10.5061/dryad.wh70rxwmv. The raw `.mat` files are not included in this repo.
- Training curves: parsed from our training log.
- Trial grids: rebuilt from the heatmap figures in our Kaggle notebook and report. Re-rendering the rebuilt grids reproduces the original figure pixels to within about one RGB level.
- Predictions: recorded test-set outputs (top-1 probability) for those trials. The page does not run the model in the browser.
