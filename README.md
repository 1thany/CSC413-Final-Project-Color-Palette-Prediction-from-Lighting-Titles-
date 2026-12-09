# Learning How Lighting Shifts Hue: Color Palettes from Pre-1900 European Paintings

## Introduction

Lighting changes not only how light or dark a scene appears, but also its hues, and artists typically learn these effects through rules of thumb that are rarely measured. We study how painters depicted different lighting conditions by learning to generate color palettes from painting titles. Our data consist of 35,676 public-domain paintings from WikiArt created before 1900. For each work, we extract a five-color palette by clustering its pixels with *k*-means in the CIELAB color space, and we pair it with the work's title and style. Our model uses a gated recurrent unit (GRU) encoder over pretrained GloVe (Global Vectors) word embeddings to read the title, combines it with the style, and uses a GRU decoder to generate the palette one color at a time as a distribution over CIELAB color bins trained with soft labels. We measure directly in the data how lighting words shift the colors of highlights and shadows, and we compare the model against three baselines (a random training palette, the average palette of the work's style, and real palettes sampled from that style) and a variant with word embeddings learned from scratch. In the data, sunset highlights are clearly yellower, while night and moonlight scenes are darker and have bluer shadows. The style average achieves the lowest mean CIELAB distance to the true palettes, but the model matches each work's own palette better in a retrieval test (an AUC of 0.595, versus at most 0.555), including for lighting titles, where all baselines fall to chance.

We address two research questions.

- **RQ1 – Measurement.** How do lighting conditions such as sunset, night, snow, and fog shift the hue and saturation of highlights and shadows in paintings, beyond changes in lightness?
- **RQ2 – Validation.** Does the trained model generate palettes close to the true palettes of unseen works, including those whose titles contain lighting terms?

### Background

We describe colors in the CIELAB color space (Sharma & Trussell, 1997), which has three dimensions, namely L\* (lightness, from black to white), a\* (from green to red), and b\* (from blue to yellow). Unlike RGB, CIELAB is designed to be approximately perceptually uniform, so that the Euclidean distance between two colors roughly matches how different they look to a human observer. We write this distance as ΔE, and a ΔE of about 2.3 is just noticeable to humans (Sharma & Trussell, 1997). Two further quantities follow from the a\* and b\* dimensions, the *hue angle* $h = \operatorname{atan2}(b^\ast, a^\ast)$, which identifies the color family (e.g., orange or blue), and the *chroma* $C = \sqrt{(a^\ast)^2 + (b^\ast)^2}$, which measures how saturated a color is. These quantities are more intuitive than RGB values. In RGB, making a color warmer requires raising its red channel and lowering its blue channel together, and each change also alters its lightness, whereas in CIELAB lightness, warmth, and saturation can be read and adjusted largely independently (a shift toward positive b\* is described as warmer and a shift toward negative b\* as cooler). To summarize an image as a palette, we use *k*-means clustering, which partitions the pixels into *k* groups so that each pixel is assigned to the group with the nearest mean color.

## Model

![Model architecture](docs/architecture.png)

*Model overview. A GRU encoder reads the title's GloVe word embeddings, and the style is embedded. The two are combined into the initial state of a GRU decoder, which generates the palette one color at a time. At each step, a softmax over 4,096 CIELAB color bins is sampled, and the chosen color's bin is fed into the next step through a learned embedding.*

### Parameters

| Part | Layer (code name) | Trained | Formula | Parameters |
|:--|:--|:--|:--|--:|
| encoder | word embedding (`emb`) | no (frozen) | 17,804 words × 300 | 5,341,200 |
| encoder | GRU (`gru`) | yes | 3 gates × (128×300 + 128×128 + 128 + 128) | 165,120 |
| encoder | style embedding (`style_emb`) | yes | 61 styles × 32 | 1,952 |
| encoder | combine, linear (`combine`) | yes | (128 + 32) × 128 + 128 | 20,608 |
| decoder | colour-bin embedding (`col_emb`) | yes | (4,096 bins + 1 start token) × 64 | 262,208 |
| decoder | GRU (`gru`) | yes | 3 gates × (128×64 + 128×128 + 128 + 128) | 74,496 |
| decoder | output, linear (`out`) | yes | 128 × 4,096 + 4,096 | 528,384 |
| **total** | | | trainable 1,052,768 + frozen 5,341,200 | **6,393,968** |

- Word embedding: 17,804 words taken only from titles in the train dataset, each word is represented with one 300-number vector (frozen means training never updates them)
- Encoder GRU: for each of 3 gates (reset, update, new): weights for the current word's vector (128x300). weights for its own previous state (128x128), and two bias vectors (128, 128))
- Style embedding: 61 styles from thr train dataset, each style is represented with a 32-number vector
- Combine: 160×128 weight matrix plus 128 biases, followed by tanh and dropout, which have no parameters
- Color-bin embedding: 1 learned vector per bin (4,096 total), plus 1 for start token, translated into 64-number vector for the decoder
- Decoder GRU: for each of 3 gates: weights for the color bin's vector (128x64), weights for its own previous state (128 x 128), and two bias vectors (128, 128)
- Output: (128x4,096) weight matrix to map decoder outputs as a probability distribution to the color bins

### Examples from the test set

Below shows example outputs of each baseline and model. Looking at model T = 0.3, best of 10's prediction: the model was able to predict fairly well the orange and brown values from "Sky at Sunset" as well as the white and grey values from "Soldiers in the snow". But it missed the mark with "View of the Isaac Cathedral at Moonlight Night", predicting a pink, reddish hue over the true blue, navy colors. This is further emphasized from its single prediction of olive/green.

![Palette examples](docs/palette_examples_best10.png)

> Example palettes for test works, one per row, chosen as the work with the median model ΔE among works whose titles contain the listed word. The first column shows the true palette, and the others show the predictions, each ordered from darkest to lightest, with its ΔE to the true palette below it. The "best of 10" columns show the sample, out of ten, closest to the true palette.

## Data

### Source

We use the WikiArt dataset hosted on Hugging Face (`Artificio/WikiArt`), a curated collection of 103,250 artworks scraped from WikiArt.org (Saleh & Elgammal, 2015). Each artwork is paired with metadata, including its title, artist, date, genre (e.g., landscape, portrait), and style (e.g., Impressionism, Realism).

Because part of the collection is still protected by copyright, we keep only works dated before 1900. Copyright in Canada expires 70 years after the artist's death, so this cutoff ensures that nearly all remaining works are in the public domain. It also excludes the 26,366 works with no recorded date. The final dataset contains 35,676 works by 894 artists across 61 styles and 41 genres, dated from 1059 to 1899.

### Summary statistics

The most common styles are Realism (6,261 works), Romanticism (6,142), and Impressionism (5,146), and the most common genres are portrait (7,884), landscape (6,271), and genre painting, i.e., scenes of everyday life (5,767). Titles vary in length (mean 4.5 words, median 4, maximum 40), which suits a sequence model, and 4.0% of titles contain non-ASCII characters, which indicates non-English titles.

Certain titles contain descriptive words for lighting, weather, season, or time of day (e.g., "sunset", "night", "snow", "fog"). In total, 1,751 artworks contain these keywords. These works are not held out of any split, so that the model learns what these terms mean and which colors they are associated with like they would with any other word. The lighting-descriptive keywords were instead used during evaluation to analyze the model's performance. For RQ1, we define a work's highlights as the brightest 25% of its pixels by its L\* value and its shadows as the darkest 25%, and compare their mean L\*, a\*, and b\* values with those of training works of the same style and genre. Keywords are matched as whole words, ignoring case, and this analysis uses the training set only. This measurement is separate from the palette extraction below, as it is computed directly from each work's pixels rather than from its five palette colors.

### Transformations (palette extraction)

For each artwork, we extract a five-color palette as follows.

1. Crop 5% from each edge to remove scanning borders and frames.
2. Downsample the image such that the longest side is scaled to exactly 128 px, which reduces noise and fine detail while preserving the overall color composition and aspect ratio.
3. Convert every pixel from RGB to the CIELAB color space, whose dimensions are organized around human color perception (see Background).
4. Group the pixels into *k* = 5 clusters with *k*-means, 3 restarts and a fixed seed, and each cluster's color is the mean of its pixels.
5. Compute the L\* value of each color cluster, and order the five colors from darkest to lightest (lowest to highest L\*).

### Train / validation / test split

Some works sharing an artist and title appear to be crops or fragments of a larger piece (e.g., *The Garden of Earthly Delights*), and others are close duplicates of one another. To avoid data leakage, we therefore place all works with the same artist and title (4,265 works, or 12% of the pre-1900 data) in the same split, even though not every such group falls into these two categories. We then split the dataset randomly into 80% training, 10% validation, and 10% test sets. As we split by groups rather than individual works, the numbers come out to 28,507 for training, 3,633 for validation, and 3,536 for testing (or 79.9 / 10.2 / 9.9% respectively).

## Training

### Training curve

![Training curve](docs/loss_curve.png)

> Training curve of final model, validation loss began plateauing at epoch 4 while training loss continued to decrease, lowest val loss at epoch 9 (5.923), training ended early when val loss began to rise

### Hyperparameter tuning

The hidden size (128 or 256), dropout rate (0.1, 0.3, or 0.5), and learning rate (5 × 10⁻⁴, 10⁻³, 2 × 10⁻³, or 4 × 10⁻³) were tuned on the validation set, while σ, batch size, embedding sizes, and weight decay were fixed. The final model configurations were chosen from hyperparameters with the lowest recorded loss when run against the validation set (then run with different random seeds to check for variability).

The final configuration uses hidden size 128, dropout 0.5, and learning rate 4 × 10⁻³. The fixed settings are AdamW (the Adam optimizer with decoupled weight decay) with weight decay 10⁻⁴, batch size 64, gradient clipping at norm 1.0, up to 20 epochs with early stopping (patience 3), σ = 5, and embedding sizes of 300 (GloVe), 32 (style), and 64 (color). The model has 1.05M trainable and 5.34M frozen parameters.

**Sweep, frozen GloVe: best validation loss (best epoch), seed 0**

| Hidden, dropout | LR 0.0005 | LR 0.001 | LR 0.002 | LR 0.004 |
|:--|--:|--:|--:|--:|
| 128, 0.1 | 5.965 (11) | 5.946 (7) | 5.935 (4) | 5.936 (3) |
| 128, 0.3 | 5.967 (12) | 5.944 (7) | 5.933 (5) | 5.927 (4) |
| 128, 0.5 | 5.969 (15) | 5.955 (10) | 5.932 (6) | **5.923 (9)** |
| 256, 0.1 | 5.966 (9) | 5.945 (5) | 5.939 (3) | 5.955 (2) |
| 256, 0.3 | 5.968 (9) | 5.946 (5) | 5.937 (4) | 5.945 (4) |
| 256, 0.5 | 5.972 (9) | 5.950 (7) | 5.932 (4) | 5.928 (6) |

| Hidden, dropout, LR | Seed 0 | Seed 1 | Seed 2 | Mean | Spread |
|:--|--:|--:|--:|--:|--:|
| 128, 0.5, 0.004 (final) | 5.923 | 5.927 | 5.932 | 5.927 | 0.010 |
| 256, 0.5, 0.002 | 5.932 | 5.933 | 5.932 | 5.932 | 0.001 |

**Word embeddings.** For the different types of embeddings, frozen GloVe came out as the clear winner. The from-scratch embeddings performed worse than frozen GloVe across all 24 combinations of hyperparameters (a best validation loss of 5.963 versus 5.927, averaged over three seeds). Notably, the from-scratch embeddings showed much earlier signs of overfitting, with a higher best validation loss (reached around the 5th epoch, versus the 10th for frozen GloVe) followed by its validation loss plateauing while the training loss continues to fall. GloVe with unfrozen vectors was also tested once, with the same settings as an unregularized frozen run, but its performance was even less desirable (a best validation loss of 6.011 versus 5.950), with the validation loss rising sharply afterwards.

**Sweep, embeddings learned from scratch: best validation loss (best epoch), seed 0**

| Hidden, dropout | LR 0.0005 | LR 0.001 | LR 0.002 | LR 0.004 |
|:--|--:|--:|--:|--:|
| 128, 0.1 | 6.083 (4) | 6.034 (3) | 5.989 (2) | 5.984 (2) |
| 128, 0.3 | 6.095 (4) | 6.042 (4) | 5.996 (2) | 5.976 (2) |
| 128, 0.5 | 6.098 (5) | 6.053 (3) | 6.002 (3) | 5.973 (4) |
| 256, 0.1 | 6.073 (4) | 6.018 (2) | 5.984 (2) | 5.988 (1) |
| 256, 0.3 | 6.084 (4) | 6.027 (2) | 5.991 (2) | 5.984 (3) |
| 256, 0.5 | 6.082 (5) | 6.032 (3) | 5.987 (2) | **5.959 (4)** |

| Hidden, dropout, LR | Seed 0 | Seed 1 | Seed 2 | Mean | Spread |
|:--|--:|--:|--:|--:|--:|
| 256, 0.5, 0.004 | 5.959 | 5.970 | 5.959 | 5.963 | 0.011 |

## Results

### Evaluation measures

The model is compared against three baselines that require no training. The random baseline outputs the palette of a randomly chosen training work and tests whether the model does better than an arbitrary painting's palette. The style-average baseline outputs the mean palette across all training works in the input's style and tests whether the title adds information beyond the style. The style-sample baseline draws 10 real training palettes of the same style, ignoring the title. Like the style average, it tests whether the title adds information beyond the style, but its palettes are real rather than averaged.

All methods are evaluated by the CIELAB distance between generated and true palettes on the test set, which we also report separately for works whose titles contain lighting terms (RQ2). Since ΔE is computed through one-to-one individual color comparisons, it does not account for differences in order or combination. We remedy this by computing all possible pairings, then taking the lowest score. In addition, as model outputs are samples of a distribution, we take a total of 10 samples (or 10 palettes) and compute both the mean and best-of-10 distance, to see how the model performs as a whole across multiple trials and at its best guess. We also report chroma, the average colorfulness of the generated colors, to detect grey, averaged palettes (real test palettes average 17.80).

For retrieval, we compare each work's generated palettes against its own true palette and the true palettes of 99 other randomly chosen test works. The retrieval area under the curve (AUC) is the fraction of those 99 that are farther away than the true palette (0.5 is chance), and top-1 is the share of works whose true palette is the closest of all 100. At generation time, the sampling temperature *T* divides the decoder's scores before the softmax, where a low *T* favors safer, more common bins, while a high *T* gives more varied ones. We report *T* = 0.05, 0.3, and 0.7.

### Quantitative results

**Palette accuracy (RQ2).** The table below shows the results on the test set. The style-average baseline performed the best in terms of mean ΔE (16.75, versus 17.75 for the model at *T* = 0.05). The model's best prediction performed better (a best-of-10 ΔE of 13.54 at *T* = 0.3, versus 13.82 for the style-sample baseline), but worse across all 10 predictions. The same pattern in mean ΔE is mirrored in the smaller subset of lighting-related titles (17.72 for the style average, versus 18.27 for the model). In the retrieval case, the model performs much better than all three baselines (an AUC of about 0.595, versus 0.501 to 0.555), and this difference is even more significant in the lighting subset (0.588 to 0.600, versus 0.452 to 0.495, at or below chance).

*Comparing model performance across different sampling temperatures against baselines on the test set. Columns marked "lighting" are computed only on works whose titles contain lighting keywords. Best-of-10 applies only to methods that produce 10 samples per work (– otherwise). Top-1 is the percentage of works whose true palette is the closest of the 100 candidates.*

| Method | Samples | Mean ΔE | Mean ΔE (lighting) | Best-of-10 ΔE | Chroma | AUC | AUC (lighting) | Top-1 (%) |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| random | 1 | 23.57 | 24.18 | – | 17.53 | 0.501 | 0.452 | 1.2 |
| style average | 1 | 16.75 | 17.72 | – | 14.90 | 0.544 | 0.495 | 1.5 |
| style sample | 10 | 22.77 | 24.14 | 13.82 | 17.87 | 0.555 | 0.490 | 1.7 |
| model T = 0.05 | 10 | 17.75 | 18.27 | 14.72 | 15.19 | 0.594 | 0.588 | 1.8 |
| model T = 0.3 | 10 | 19.42 | 19.78 | 13.54 | 15.59 | 0.596 | 0.593 | 2.0 |
| model T = 0.7 | 10 | 21.75 | 22.09 | 14.26 | 17.66 | 0.595 | 0.600 | 1.8 |

**Lighting shifts (RQ1).** The figure below shows the shifts for ten lighting words. Not every lighting word reveals a significant difference, but the most noticeable is "sunset", whose highlights have a relatively higher b\* value (+11.2, more yellow and less blue), as well as "night" and "moonlight", both of which have darker L\* values for both their highlights (−11.7 and −11.0) and shadows (−7.6 and −7.0). The shadows of "night", "moonlight", and "snow" are also bluer (b\* of −4.5, −4.4, and −4.1).

![RQ1 lighting shifts](docs/rq1_shifts.png)

*Shifts in highlight and shadow colors for works whose titles name a lighting condition, compared with training works of the same style and genre, in CIELAB units. The color of each bar signals the direction of the color shift, while its height signals the magnitude of the shift. The top panel shows highlights (the brightest 25% of pixels) and the bottom panel shows shadows (the darkest 25%). Error bars show ±2 standard errors, and \* marks shifts at least three standard errors from zero (p < 0.003).*

### Is the performance reasonable?

Since the style average is an average, it will not perform extremely poorly on any specific work when compared to the whole set, but it also will not perform exceptionally on any work. Our model behaves differently. The higher the *T*, the less the model sticks to its top choices, and the more likely it is to hit or miss. From a statistical point of view, the increased mean ΔE is not great, but for the goal of this study, which is to recommend distinctive palettes, the model does a better job than the style average (see the palette examples above). This shows that mean ΔE alone is a flawed measure for this goal, while the retrieval results show that the model also picks up a real signal from the title.

AUC serves well as a complement, since it provides relative scores. It only shows that a prediction fits its own target palette better than other works' palettes, and not that the prediction is objectively accurate. It also depends on the patterns of each style, since style alone already lifts AUC above chance (0.544 to 0.555), so the model's additional gain is what the title adds. For lighting titles, all of the baselines fall to around chance. This shows that works whose titles name a lighting condition are less typical of their style, so style alone no longer predicts their palettes, while the model, which reads the lighting words, still does (0.59 to 0.60).

A lower *T* gives a better mean ΔE, but falls into the same pitfall as the style average, where chroma values are low. The predictions at least still respond to the input, as the AUC at *T* = 0.05 remains 0.594 overall and 0.588 for lighting titles.

For RQ1, we see aspects of the "warm light, cool shadows" rule of thumb, but it is not uniformly applied to all lighting conditions. "Night" and "moonlight" have darker highlights, which is logical as there is little light at night, and their shadows, along with those of "snow", lean toward blue. "Sunset" is the only word with a significant lean toward yellow in its highlights, and its shadows actually lean slightly toward red rather than blue, though not significantly.

Finally, our palettes are ordered from darkest to lightest rather than by how much of the painting each color covers, which was the order we initially planned. With the share order, neighboring colors often cover nearly the same share of the painting, so two very similar paintings can list the same colors in a different order, which makes the training targets noisy. A model trained in that order also tended to repeat the same color, since teacher forcing never exposes it to its own repeated predictions, while a lightness order cannot repeat a color, as each color is lighter than the last. The lightness order also lines up highlights and shadows for RQ1, and since the model does not predict shares and ΔE ignores the order through its pairing, nothing that we measure is lost. The cost is that the model never learns which color dominates a painting, so a small bright accent counts as much as a large background. Predicting the shares as well, or training with a loss that ignores order in the same way as the metric, is a natural extension.

## Ethical Considerations

**Data Collection.** Many artworks from WikiArt may not have proper consent given by their creators to be used as data for training models, so we limit our usage to only those available as public domain, in other words, artworks from artists who have been deceased for at least 70 years. We approximate this by restricting our dataset to artworks created before 1900. This also avoids the inclusion of AI-generated images, and thus the risk of model collapse (training from outputs of another model, causing errors to compound and results to drift from the source material) (Shumailov et al., 2024). Content on WikiArt is supplied by its users, which means its collection comes specifically from the users' tastes and choices, and a majority of its artworks are European. Therefore, we limit the results of our study to only apply to European artworks and trends.

**Usage.** The results are intended to help aspiring artists learn common color choices used by previous artists and experiment with them on new combinations of inputs and subjects. As the findings and results of our study come from averages of samples with limited representation, the outputs alone will not guarantee an accurate replication of the original art style.

## Authors

Solo project.

## References

- Saleh, B., & Elgammal, A. (2015). Large-scale Classification of Fine-Art Paintings: Learning The Right Metric on The Right Feature. *arXiv:1505.00855*.
- Sharma, G., & Trussell, H. J. (1997). Digital Color Imaging. *IEEE Transactions on Image Processing*, 6(7), 901–932.
- Shumailov, I., Shumaylov, Z., Zhao, Y., Papernot, N., Anderson, R., & Gal, Y. (2024). AI models collapse when trained on recursively generated data. *Nature*, 631, 755–759.
