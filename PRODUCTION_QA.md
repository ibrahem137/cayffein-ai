# Production QA

- **Public app:** [cayffein-ai.streamlit.app](https://cayffein-ai.streamlit.app/)
- **Repository:** [ibrahem137/cayffein-ai](https://github.com/ibrahem137/cayffein-ai), confirmed private
- **Functional release:** `5b5429145609647bf8a8678ea68582943ebc0d14`
- **Repository baseline during QA:** `2794057926d5241c4dac4b3ebdaa44c9e85d572f`, which only added Codespaces configuration.

The deployed app rendered with HTTP 200 in fresh signed-out Chrome contexts. All six pages, including both evaluation tabs, passed at 1440 × 1000 and 390 × 844 with no page-level horizontal overflow. The desktop run exercised all four built-in scenarios. The mobile run repeated Mild Afternoon Fatigue and verified the mobile navigation and reset.

| Simulated scenario | Predicted class | Model probability |
|---|---|---:|
| Sustained / Negligible Crash | Sustained / Negligible Crash | 99.49% |
| Mild Afternoon Fatigue | Mild Afternoon Fatigue | 97.86% |
| Moderate Crash & Lethargy | Moderate Crash & Lethargy | 96.98% |
| Severe Crash & Tachycardia | Severe Crash & Tachycardia | 99.89% |

All four labeled probability vectors matched independent local inference from the frozen bundle. Each vector summed to 1. The test cards showed 78.31% accuracy, 0.7856 macro F1 and 0.9436 macro OvR ROC-AUC. Archived validation bars, the confusion matrix, ROC curves, permutation values, and the two reconstruction loss series matched the release artifacts. The visible PCA table matched the separate validation experiment. The original source, model, data, and metrics were preserved. All 19 local automated tests passed.

No application exceptions or missing assets were observed in the production browser sessions. The Streamlit wrapper returned a 403 for an app-event request and 404 responses for user-details requests in anonymous sessions. Rendering and inference completed. Admin-only build logs, other browser engines, and a full accessibility audit were outside this check. No blocking issue was observed.
