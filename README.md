# Evaluating Machine Learning Predictions

**CS771 · IIT Kanpur · Autumn 2026**

This course project studies how to check whether machine learning predictions can be trusted. It starts with noisy air-quality measurements and a chronological forecast evaluation, then uses controlled experiments to examine two things a prediction score can hide: numerical error in gradients and how a transformer adapts to context.

| Study | What was tested | Main result |
| --- | --- | --- |
| [PM2.5 forecasting](forecasting/pm25_forecasting.ipynb) | Next-day noon forecasts at 468 Bihar stations, after a separate analysis of raw Kanpur sensor data | A residual ridge model reduced validation RMSE from **32.75 to 29.16 µg/m³** versus persistence. |
| [Numerical stability](model-behavior/stable_softmax.ipynb) | PyTorch cross-entropy gradients against a high-precision reference | In a five-class CPU experiment, the target gradient rounded to zero at margins of **16.64** in float32 and **36.74** in float64. A log-odds formulation preserved the gradient beyond those thresholds. |
| [In-context learning](model-behavior/in_context_learning.ipynb) | A small transformer, an EM mixture, and exact Bayes prediction on synthetic Markov sequences | The transformer came within **0.0152 nats/token** of Bayes on the four training concepts. Diverse pretraining brought it much closer to a counting predictor on a held-out concept. |

## 1. Forecasting and mapping PM2.5

The workflow flags anomalous Kanpur sensor readings and aggregates 15-minute readings to hourly values. The separate Bihar experiment trains through August 2024 and evaluates September–November 2024 noon targets. The selected model fits a ridge regression to the error of persistence using hourly, spatial, calendar, and multiday features.

| 24-hour forecast | Validation RMSE (µg/m³) | Validation MAE (µg/m³) |
| --- | ---: | ---: |
| Persistence | 32.75 | 17.47 |
| Fixed ridge baseline | 29.58 | 18.16 |
| Residual ridge | **29.16** | **17.02** |

The selected model improved overall RMSE by 11.0% over persistence and 1.4% over the fixed ridge baseline. In November, its RMSE was 43.12 versus 43.06 for the fixed ridge baseline. The [monthly metrics](forecasting/results/validation_metrics.csv), [lead-time comparison](forecasting/results/lead_time_metrics.csv), and [feature ablation](forecasting/results/ablation.csv) show where the gain came from. After model selection, the forecaster was refit through November. December test results are unavailable.

<details>
<summary>View Bihar forecast maps</summary>

![Observed and forecast PM2.5 maps for clean, polluted, and high-error days](forecasting/results/forecast_maps.png)

Both surfaces use the same inverse-distance interpolation. Station errors are the primary evaluation because the grid has no independent measurements.

</details>

## 2. Numerical stability and in-context learning

- **Softmax cross-entropy.** Max-shifting prevents exponential overflow, but the target gradient can still collapse when a probability close to one is rounded before subtraction. The notebook derives the target gradient from non-target log-odds and tests it across data types, logit margins, and class counts. See the [gradient comparison](model-behavior/results/gradient_magnitude.png).
- **Latent-variable inference.** A 105,224-parameter transformer was compared with exact Bayes, a fitted EM mixture, an oracle, and a pooled bigram model. A held-out linear probe decoded the concept posterior with an R² of 0.808. That measures decodability. The notebook also tests whether removing probe directions changes predictions and shows how the task distribution seen during training affects adaptation to a new concept. See the [predictor comparison](model-behavior/results/predictor_comparison.png) and [pretraining diversity result](model-behavior/results/pretraining_diversity.png).

## Reproduce the experiments

Use Python 3.12 in an activated virtual environment. From the repository root, install the dependencies and start JupyterLab.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

Run each notebook top to bottom in a fresh kernel. The forecasting notebook needs the [five course-provided CSVs](forecasting/data/README.md). With those files in place, it regenerates the cleaned data and fits `forecaster/model.pkl`. The model-behavior notebooks need no external data. In-context training uses CUDA if PyTorch detects it and can take longer on CPU. Saved GPU results may vary slightly across hardware and PyTorch versions.

The notebooks retain outputs from the course experiments. The `results/` folders contain selected tables and figures for review. Regenerated outputs and fitted forecasting models are local artifacts.

## Credits

The two mini-projects were completed for CS771 at IIT Kanpur. The course team supplied the air-quality data, the Markov-chain simulation, and the TinyGPT training setup. The notebooks retain the original AI-use disclosures.
