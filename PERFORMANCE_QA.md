# Performance and responsive QA

December 16, 2026 · Local release candidate for owner review.

The baseline is the local release at `1014b80`. The public app was inspected separately in a signed-out Chrome context. The candidate runs on loopback with the same Python 3.13.17 environment, pinned dependencies, dataset, frozen inference bundle, and evaluation artifacts.

## Findings and changes

| Finding | Evidence and change |
| --- | --- |
| Data Explorer transferred row-level values for two charts | The default histogram and box plot each carried 8,000 observations. The candidate sends 28 shared histogram bins per class and five box statistics per class. Histogram edges can differ from Plotly's previous automatic edges. Each histogram still counts every matching record. The quartiles and 1.5×IQR whiskers follow the original Plotly calculation and matched all four baseline caffeine-dose boxes. Category counts and Pearson correlations still use the matching records. |
| The validation view paid for held-out charts immediately | Streamlit 1.45 computed both tab bodies and sent their output on entry. An evaluation selector now renders only the active view. The ranked archive can be sorted in a fragment, so sorting rerenders only the leaderboard. |
| Interactive grids obscured scientific context on narrow screens | The 390 px validation grid was 358 px wide. Horizontal scrolling could hide the model and representation while showing metrics. Chrome inspection also reproduced desktop Fullscreen expansion from 944 px to 1,416 px. Ordinary click and wheel actions kept the outer grid size in the sampled runs. The candidate uses fixed-layout tables with semantic headers, numeric alignment, and stacked labeled rows when content is narrow. The probability table keeps its two-column layout. |
| Static assets and figures were processed on repeated selections | Dataset statistics, released evaluation tables, figure construction, and the four public scenarios use data caching. Cached Explorer results are bounded to 32 filter combinations. The frozen model still uses resource caching. User inputs and predictions live in the browser's Streamlit session, and leaving Live Prediction clears the previous result. |
| Some chart labels crowded small plots | Long category and class labels wrap. Heatmaps use shorter axis labels, full predictor labels on hover, and a horizontal color scale. The displayed confusion counts, ROC points, and permutation-importance values come from the original held-out artifacts. |

Data Explorer contains charts, metric cards, and native filters. The four table components are the archived validation leaderboard, PCA comparison, held-out class metrics, and prediction probabilities. [Streamlit 1.45 tabs documentation](https://docs.streamlit.io/1.45.0/develop/api-reference/layout/st.tabs).

## Measurements

Chrome 159 on the same Windows host. For each width and version, five recorded interactions followed a discarded warm-up. Wall time runs from the real navigation or selector action until the expected heading and visible charts appear. Payload is the incoming Streamlit application WebSocket frame length in bytes through 100 ms after render. CDP layout counts are recorded over the same window. These measurements cover the page interactions and do not estimate compressed network transfer.

| Viewport and interaction | Median visible render, before → after | WebSocket bytes, before → after | CDP layout count, before → after |
| --- | ---: | ---: | ---: |
| 1440 px · Open Data Explorer | 481.1 → 464.5 ms | 228,493 → 25,829 | 59 → 53 |
| 1440 px · Open validation | 490.3 → 211.8 ms | 74,225 → 19,884 | 47 → 25 |
| 1440 px · Switch to held-out test | 103.4 → 341.4 ms | 0 → 43,525 | 30 → 46 |
| 390 px · Open Data Explorer | 783.9 → 877.9 ms | 228,493 → 25,829 | 115 → 130 |
| 390 px · Open validation | 789.9 → 582.6 ms | 74,225 → 19,884 | 115 → 79 |
| 390 px · Switch to held-out test | 106.2 → 332.5 ms | 0 → 43,525 | 37 → 54 |

Data Explorer sent **88.7% fewer bytes**. Its visible render was **3.5% faster at 1440 px** and **12.0% slower at 390 px** in these samples. Mobile layout work increased despite the smaller transfer. Validation sent **73.2% fewer bytes**, and its median render improved **56.8% on desktop** and **26.2% at 390 px**.

Opening the held-out view now incurs its own server round trip and chart rendering. The baseline toggle was quick because the initial validation navigation had already paid for those charts.

The first local desktop Overview was observed at 6.11 s for the baseline and 3.75 s for the candidate. Their process and cache conditions differed, so these one-off observations do not measure a startup improvement.

The signed-out production Overview returned HTTP 200 and rendered in 13.21 s on desktop and 12.63 s at 390 px, with one observed load per width. The warmed desktop sample took 1,146.9 ms to show Data Explorer, 828.8 ms to show validation, and 99.7 ms to switch to held-out results. At 390 px those times were 1,061.5 ms, 1,020.3 ms, and 128.6 ms. These first-load observations include browser, network, and hosting time. Provider cold-start state and hosted candidate performance remain unmeasured.

## Browser and automated checks

Chrome exercised Overview, Data Explorer, Model Evaluation Lab, Autoencoder Research, Live Prediction, and About & Methodology at **320, 375, 390, 430, 768, 1024, 1440, and 1920 px**. All 48 page-width visits passed. Sidebar navigation, the return to Live Prediction, and both evaluation views worked. With the sidebar closed on narrow screens, the document and main content fit the viewport. The metric cards stacked through 430 px. The pass included touch emulation through 768 px and mouse interactions at wider widths.

Table widths, heights, and row geometry stayed stable during the tested click, double-click, wheel, tap, and touch-scroll actions. Numeric text fit its cells. The archive displayed all ten rows and sorted by accuracy. PCA kept both rows at eight decimal places, and the held-out view presented all four class rows. Validation and held-out charts rendered separately. The candidate run recorded zero browser page exceptions, console errors, Streamlit exceptions, and missing-asset notices in these workflows.

The existing baseline suite passed **19 tests**. The expanded suite passed **22 tests** in the working tree (9.90 s) and **22 tests** against the candidate (10.81 s). It covers the default charts' observation totals and box statistics, leaderboard sorting, stale-result clearing, prediction parity, and the original inference and page contracts. Confusion counts, ROC coordinates, and importance values matched their artifacts. The test sources are maintained in the private development workspace.

All four realistic input scenarios ran through the frozen classifier on desktop. For each, the test compared all four unrounded chart probabilities to the frozen-model reference with absolute tolerance `1e-12` and checked that they summed to one. The Mild scenario also passed on both 320 px and 390 px viewports. Reset cleared the result and restored manual entry.

| Scenario and predicted class | Displayed model probability |
| --- | ---: |
| Sustained / Negligible Crash | 99.49% |
| Mild Afternoon Fatigue | 97.86% |
| Moderate Crash & Lethargy | 96.98% |
| Severe Crash & Tachycardia | 99.89% |

## Scientific controls

SHA-256 matched the baseline for the dataset and all nine released artifacts. Git confirmed byte-identical inference code, pinned requirements, and Streamlit configuration. Both versions use the same frozen classifier. The Original Features and Autoencoder archive and the separate eight-component PCA experiment remain validation evidence. The frozen original-feature classifier still reports **78.31% accuracy**, **0.7856 macro F1**, and **0.9436 macro ROC-AUC** on the 1,600 held-out records. The educational caveats and clinical limitations remain visible.

| Asset | SHA-256 |
| --- | --- |
| `data.csv` | `abd6b29a363e4feb58e66e788c98e04ec52e66650bb99713caca49b15656cadb` |
| `artifacts/inference_bundle.joblib` | `a935a236ada1c31ce223202fae7a17836fc942b7994ec9e075bf205c57e1183f` |

## Screenshots and review status

The README gallery includes candidate captures for [Data Explorer](docs/assets/screenshots/data-explorer.png), [validation](docs/assets/screenshots/evaluation-validation.png), [held-out diagnostics](docs/assets/screenshots/evaluation-held-out.png), [desktop prediction](docs/assets/screenshots/live-prediction-result.png), and [mobile prediction](docs/assets/screenshots/mobile-prediction.png). Full diagnostic evidence, including the before-and-after table captures and raw benchmark samples, is in the private workspace QA directory.

The responsive checks used Chrome on Windows with emulated mobile viewports and touch. Physical devices, other browsers, and sustained multi-user load remain unmeasured. GitHub confirmed the repository is private and remote `main` is `5c2a74a`. The local release commit awaits publication approval. Hosted QA for the candidate will require a deployment.
