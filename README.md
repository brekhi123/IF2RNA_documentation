# IF2RNA

**Predicting regional gene expression from immunofluorescence microscopy**

[Architecture](#architecture) · [Worked example](#worked-example) · [Results and limitations](#results-and-limitations) · [Future work](#future-work)

Can an image distinguish two regions of the same organ that express different levels of a gene? IF2RNA investigates this question using GeoMx immunofluorescence (IF) images paired with RNA measurements from colon, kidney, liver and lymph node tissue.

The project adapts [SEQUOIA](https://github.com/gevaertlab/sequoia-pub) to fluorescence microscopy. The baseline combines a **ResNet50 image encoder** with a **ViS transformer** to predict an expression profile for each region of interest (ROI) or segment.

## Architecture

One region contains many image patches but has only one measured RNA profile. The model must learn how to combine evidence from the patches before predicting expression.

~~~mermaid
flowchart LR
    A["IF image"] --> B["256 × 256<br/>patches"]
    B --> C["ResNet50<br/>Feature extraction"]
    C --> D["K-means<br/>100 vectors"]
    D --> E["ViS<br/>Summary Mixing"]
    E --> F["Mean pooling<br/>+ regression"]
    F --> G["ROI expression<br/>profile"]
    style C fill:#dbeafe,stroke:#2563eb,color:#172554
    style E fill:#ccfbf1,stroke:#0f766e,color:#134e4a
~~~

| Component | Role | Training |
| --- | --- | --- |
| **ResNet50** | Encodes each patch as 2,048 visual features | Frozen during RNA prediction training |
| **K-means** | Groups similar embeddings and pads the collection to a fixed length | Fitted separately for each region |
| **ViS** | Updates each vector using information from the entire region | Learned from training slides |
| **Regression head** | Maps the pooled region vector to one value per gene | Trained jointly with ViS |

## Worked example

Follow **ROI 007 on liver slide S5** from image to prediction. The sample and values are fictional. The example keeps the baseline image dimensions and uses two genes to make the final calculation easy to follow.

### 01 · Match the image to its RNA profile

Suppose ROI 007 appears in the third row of the segment metadata. The pipeline uses the image name to locate the crop and the row position to select the third assay column after removing metadata. This assumes the two tables have matching order.

| Image | Region | Gene A | Gene B |
| --- | --- | ---: | ---: |
| 512 × 512 RGB pixels | S5 · ROI 007 | 3 | 7 |

### 02 · Extract image patches

A 512 × 512 crop yields four non-overlapping windows. Assume all four pass the background filter. The default preprocessing repeats patches at random until it has 100 inputs.

~~~text
       512 pixels
    ┌───────┬───────┐
    │   A   │   B   │     Each window is 256 × 256 pixels
    ├───────┼───────┤
    │   C   │   D   │     A B C D B A A C … → 100 patches
    └───────┴───────┘
~~~

There are still only four distinct views of the tissue.

### 03 · Extract visual features with ResNet50

The same frozen ResNet50 processes every patch. Its final pooling layer produces a vector of **2,048 features** before the image classifier. The RNA model uses those features directly.

~~~mermaid
flowchart LR
    A["Patch A<br/>256 × 256 × 3"] --> R["ResNet50"]
    B["Patch B<br/>256 × 256 × 3"] --> R
    R --> X["Vector A<br/>2,048 features"]
    R --> Y["Vector B<br/>2,048 features"]
    style R fill:#dbeafe,stroke:#2563eb,color:#172554
~~~

For ROI 007, stacking the outputs gives a **100 × 2,048 matrix**. Each row describes one patch. Each column is a learned feature. Individual columns have no established biological interpretation.

### 04 · Build the input to ViS with K-means

Assume the four distinct patches produce four distinct feature vectors. The pipeline limits the number of clusters to the number of unique vectors available.

**K = min(100 requested centers, 4 distinct vectors) = 4**

~~~text
ResNet50 vectors     A  B  C  D  B  A  A  C  …     100 rows
Cluster centers      C  A  D  B                      4 rows
Input to ViS        [C  A  D  B] × 25              100 rows
~~~

The four centers repeat to match the 100 learned positions in ViS. Their order need not match the original image grid. Four is specific to this example, and the five folds used for evaluation are a separate setting.

### 05 · Prepare targets and hold out slide S5

The baseline transforms each RNA value with **ln(1 + expression)**. Gene A becomes ln(4) ≈ 1.39 and gene B becomes ln(8) ≈ 2.08.

In this round of five-fold cross-validation, all regions from S5 stay together in the test set.

| Partition | Purpose |
| --- | --- |
| Training slides | Update ViS and the regression head to reduce mean squared error |
| Validation slides | Monitor prediction error and decide when to stop |
| Test slides, including S5 | Measure performance after fitting |

Training stops after 20 consecutive epochs without a lower validation error, or at the 200-epoch limit.

### 06 · Combine local and regional information with ViS

Consider the vector for patch A. What does it look like on its own, and how does it compare with the rest of ROI 007? **Summary Mixing** gives each vector access to both kinds of information.

~~~mermaid
flowchart TD
    X["ROI 007 · 100 vectors"] --> L["Local path<br/>Transform each vector separately"]
    X --> S["Regional path<br/>Transform vectors and average them"]
    S --> R["Share one summary with all 100 positions"]
    L --> C["Combine each local vector<br/>with the regional summary"]
    R --> C
    C --> F["Feed-forward network<br/>Refine each updated vector"]
    F --> O["100 updated vectors × 2,048 features"]
    style S fill:#ccfbf1,stroke:#0f766e,color:#134e4a
    style C fill:#ccfbf1,stroke:#0f766e,color:#134e4a
~~~

Each of the **six ViS blocks** uses 16 heads, each learning its own summary. A shared summary lets information travel between patches without calculating a separate score for every pair. At fixed feature widths, this makes the mixing cost grow linearly with the number of vectors.

### 07 · Pool the vectors and predict expression

The averaging inside ViS helps update every vector. **Final mean pooling** has a different job. It averages each feature column across all 100 updated rows to produce one representation of ROI 007.

~~~text
100 × 2,048    Updated ViS vectors
     ↓         Mean pooling over 100 rows
  1 × 2,048    One vector for ROI 007
     ↓         Layer normalization
     ↓         Linear regression head
  1 × 2        Predicted expression for genes A and B
~~~

To see the regression arithmetic, shrink the normalized ROI vector to two features, **[−1, 1]**. Each gene has its own learned weights and bias.

| Gene | Feature weights | Bias | Calculation | Prediction |
| --- | --- | ---: | --- | ---: |
| A | 0.20, 0.69 | 1.00 | −0.20 + 0.69 + 1.00 | **1.49** |
| B | 0.10, 0.48 | 1.50 | −0.10 + 0.48 + 1.50 | **1.88** |

<details>
<summary><strong>Python example · Mean pooling, regression and error calculation</strong></summary>

This standalone illustration starts with two simplified outputs from ViS. It uses hand-picked weights and assumes nonzero variance. The research model uses learned LayerNorm parameters and a numerical stabilizer.

~~~python
from statistics import fmean, pstdev

# Two updated patch vectors, each with two features
patches = [(1.0, 3.0), (3.0, 5.0)]
roi = [fmean(column) for column in zip(*patches)]  # [2, 4]
center, scale = fmean(roi), pstdev(roi)
x = [(value - center) / scale for value in roi]  # [-1, 1]

# Each gene has its own pair of weights and bias
heads = {"A": (0.20, 0.69, 1.00), "B": (0.10, 0.48, 1.50)}
predictions = {
    gene: w1 * x[0] + w2 * x[1] + bias
    for gene, (w1, w2, bias) in heads.items()
}
targets = {"A": 1.39, "B": 2.08}
mse = fmean((predictions[g] - targets[g]) ** 2 for g in targets)
print({g: round(p, 2) for g, p in predictions.items()}, round(mse, 3))
~~~

</details>

### 08 · Evaluate predictions across regions

For ROI 007, the rounded prediction errors are +0.10 and −0.20. Their mean squared error is **(0.10² + 0.20²) / 2 = 0.025**.

To calculate a gene's Pearson correlation, read down its measured and predicted columns across multiple held-out regions.

| Held-out region | A measured | A predicted | B measured | B predicted |
| --- | ---: | ---: | ---: | ---: |
| **S5 · 007** | **1.39** | **1.49** | **2.08** | **1.88** |
| S6 · 002 | 2.39 | 3.49 | 1.08 | 0.88 |
| S7 · 004 | 3.39 | 2.49 | 3.08 | 2.88 |

Gene A has **r = 0.5**. Gene B has **r = 1.0** even though every prediction is 0.20 too low. Correlation captures how well the predictions track variation. Absolute error reveals the consistent underestimate.

---

## Results and limitations

The original ResNet50 + ViS run used five-fold cross-validation grouped by slide. The team pooled held-out predictions for **941 regions and segments across 11,981 genes** and calculated a Pearson correlation for each gene across samples. The private experiment log and March 2026 baseline summary report the following results. They have not been independently reproduced for this overview.

### Baseline performance

| Metric | Reported value |
| --- | ---: |
| Median gene-wise Pearson r | 0.766 |
| Genes with Pearson r above 0.5 | 94.2% |
| Mean absolute error on the log1p scale | 0.431 |

### Comparison with an image-free predictor

For each gene, the image-free predictor assigned every test region the average expression measured in the same organ across other folds. Its **mean** correlation exceeded that of the image model.

| Predictor | Information used | Mean Pearson r |
| --- | --- | ---: |
| ResNet50 + ViS | Real IF images | 0.735 |
| Organ average | Organ identity and expression from other folds | **0.854** |

**Why can an organ average score so well?** Imagine a gene that is consistently more active in liver than kidney. Predicting a single average for each organ can capture that difference while missing every difference between liver regions.

The comparison leaves three questions open.

- **Which cues mattered?** Stain panels and tissue structure both vary across organs. The pooled scores cannot separate their effects.
- **Were the groups independent?** The split used slide-derived identifiers. Donor separation still needs confirmation.
- **Were the comparisons equivalent?** The organ average could use validation rows. Gene filtering also used missingness across the full cohort, and missing values were filled with zeros.

## Future work

### Can synthetic IF improve predictions from routine histology?

ROSIE generates synthetic fluorescence images from hematoxylin and eosin (H&E) slides. The project prototyped this workflow on a separate breast tissue cohort. No performance score was reported.

~~~mermaid
flowchart LR
    A["Real IF"] --> B["ResNet50 + ViS"]
    C["H&E"] --> D["Direct SEQUOIA prediction"]
    C --> E["ROSIE"] --> F["Synthetic IF"] --> G["ResNet50 + ViS"]
    B --> H["Compare with RNA measured<br/>in the same regions"]
    D --> H
    G --> H
    style E fill:#fef3c7,stroke:#b45309,color:#78350f
~~~

1. **Validate the real-IF baseline.** Verify donor identities and assay matches, select genes within training folds, and measure within-organ performance using identical training populations. Confirm which saved model state was evaluated.
2. **Match the tissue.** Obtain H&E, real IF and RNA measurements for the same held-out regions. Align magnification, stain channels, genes and expression scales.
3. **Isolate the contribution of ROSIE.** Compare direct H&E predictions with predictions from synthetic IF. Report correlation, absolute error and uncertainty across donors.

---

## Project scope

This case study describes a collaborative adaptation of [GevaertLab’s SEQUOIA](https://github.com/gevaertlab/sequoia-pub). The worked example illustrates the method. The research code, data, model weights and experimental outputs remain private.
