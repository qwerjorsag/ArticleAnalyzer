# Cocoa price forecast — BiLSTM + article signals

**Datum běhu:** 2026-11-18
**Cutoff:** poslední data, která model viděl = **2024-12-01**
**Forecast window:** 2025-01 → 2026-09 (21 měsíců, všech 21 má actuals)

## TL;DR

| model | RMSE | SMAPE | directional acc |
| :--- | ---: | ---: | ---: |
| naive_last_train (`$2621`) | 4 497 | 51,5 % | 0 % |
| **BiLSTM baseline** | **4 241** | **86,5 %** | 55 % |
| **BiLSTM + article ridge** | **1 853** | **28,8 %** | **60 %** |

- BiLSTM sám o sobě **katastrofálně selhal** (worse SMAPE než naive) — predikuje mean-revert na ~$1 850, protože v tréninku 1992-2022 nikdy neviděl cenu nad ~$3 500.
- **Článkový residual model (ridge na reziduálech) ušetřil 56 % RMSE** proti baseline BiLSTM a 5 pp directional accuracy. In-sample R² ridge = **0,741**.
- Výsledek je **jediný případ**, kdy článkový signál skutečně pomohl — a to protože **BiLSTM baseline byl tak špatný**, že pro ridge zůstal strukturovaný residuál korelovaný s objemem článků o cocoa krizi.

## Pipeline

```
train     1992-01 → 2022-12   (372m)   BiLSTM fit_A → forecast 2023-2024
validation 2023-01 → 2024-12  (24m)    residual = actual − fit_A → Ridge features
train     1992-01 → 2024-12   (396m)   BiLSTM fit_B → forecast 2025-2026
forecast  2025-01 → 2026-09   (21m)    combined = fit_B + Ridge(features)
```

**BiLSTM config:** `hidden=96, layers=2, dropout=0.2, lags=24, epochs=80, patience=12`, random_state=42. Recursive 1-step forecasting.

**Článkové features (horizon-weighted carry):** článek z měsíce `m_pub` s `horizon=h` přispívá do měsíců `m_pub+1 … m_pub+h` s váhou `(h−lag+1)/h`. 6 sloupců:
- `bull_strength`, `bear_strength` — `Σ value_i × weight_i` filtrováno podle direction
- `signed_strength = bull − bear`
- `n_bull_carry`, `n_bear_carry`, `n_articles_carry` — vážené počty

Features pokrývají 2022-01 → 2026-09, zdroj: `cocoaArticles/scoring/article_cocoa_direction_value_horizon_scores.jsonl` (70B scoring).

**Ridge:** `alpha=5.0`, StandardScaler na features. In-sample R² = 0,741 na 24 validation bodech.

## Co BiLSTM baseline reálně dělá

| date | actual | BiLSTM | residual |
| :--- | ---: | ---: | ---: |
| 2023-01 | 2 540 | 2 438 | +102 |
| 2024-01 | 4 753 | 2 570 | +2 183 |
| 2024-05 | 8 877 | 2 589 | +6 288 |
| 2024-09 | 6 422 | 2 612 | +3 810 |
| **2024-12** | **10 412** | **2 621** | **+7 791** |

BiLSTM konverguje k ~$2 600 (historický mean) během prvních pár kroků a zbytek horizont v podstatě stagnuje. Trend residualů je silně monotónní (korelace s časem) — to znamená, že model sám o sobě nemůže v regimu posledních 2 let fungovat. **Ridge na reziduálech dostává strukturovaný, ne-random signál** k učení.

## Co udělal článkový ridge

**Ridge coefficients** (po StandardScaler):

| feature | mean | scale | coef |
| :--- | ---: | ---: | ---: |
| bull_strength | 21,78 | 10,19 | **+928,6** |
| bear_strength | 7,93 | 3,21 | +621,7 |
| signed_strength | 13,85 | 9,86 | +756,7 |
| n_bull_carry | 8,84 | 3,44 | +45,3 |
| n_bear_carry | 5,48 | 2,28 | +622,8 |
| n_articles_carry | 18,29 | 4,29 | **−924,5** |
| intercept | | | +2 769 |

Dominantní dvojice: `+bull_strength` a `−n_articles_carry`. Interpretace: ridge zvedá forecast tam, kde je bull-váha článků nadprůměrná, ale zároveň odečítá podle celkového objemu článků (kontroluje autokorelaci "víc článků = všechny strengths vyšší"). To vede k citlivosti na **intenzitu bullish narativu**, ne jen na počet článků.

## Forecast vs actual (vybraných 5 bodů)

| date | actual | BiLSTM | combined | ΔBiLSTM | Δcombined |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2025-01 | 10 710 | 4 651 | **8 378** | −6 060 | −2 333 |
| 2025-05 | 9 001 | 2 772 | **6 397** | −6 229 | −2 604 |
| 2025-09 | 7 007 | 2 285 | **5 119** | −4 722 | −1 888 |
| 2026-03 | 3 241 | 2 040 | **3 636** | −1 202 | **+395** |
| 2026-09 | 5 919 | 1 854 | **2 479** | −4 065 | −3 440 |

- Combined zůstává pod actualem **systematicky** (ridge nevytvoří přirážku větší než historický validation residual průměr ≈ $2 769).
- Když cena v 2026-03 propadne na $3 241, combined je přesně na $3 636 — ridge dokázal reagovat na článkový cool-down.
- V 2026-09 cena odrazila na $5 919, ale články v té době byly už méně bull-dominantní — combined zůstalo na $2 479.

## Interpretace a limity

1. **Výsledek "+TEXT >> BiLSTM" neznamená, že články predikují cenu.** Znamená, že BiLSTM baseline byl tak špatný (nestacionární data, žádná log transformace, historická normalizace neseděla), že **jakákoliv** korekce obsahující "ceny jsou stále vysoké" by pomohla. Ridge tady použil článkové features jako trend-proxy.
2. **Ridge in-sample R² 0,74 na 24 bodech** je rizikové — model mohl overfitnout na strukturu validation residuálů (které jsou monotónně rostoucí). Overfit by se projevil tím, že forecast správně ride trend 2023-2024, ale nezachytí reversal 2026. V datech se to děje — v 2026-09 je RMSE 3 440 USD pod actualem.
3. **Pro čistou ablaci článkového signálu by bylo potřeba lepší baseline** (log-transform, SARIMA s externími regresory, nebo BiLSTM s rolling mean/trend decomposition). Signal-backtest z 2026-11-16 (`data/artifacts/signal_backtest/cocoa_llama33_70b/`) na klasických baselines ukázal, že **článkové signály samy o sobě forecasty nezlepšují**. Náš výsledek je kompatibilní: články pomáhají jen jako náhrada chybějícího trendu.
4. **Directional accuracy 60 %** (vs 55 % BiLSTM) je slabé zlepšení a může být náhodou na 21 bodech.

## Co by stálo za to zkusit dál

- BiLSTM na `log(price)` nebo `Δlog(price)` — stationarizace.
- Delší lags (36-48 měsíců) + větší hidden size (192-256).
- SARIMA(X) místo BiLSTM — cocoa má sezónnost (Easter, Halloween peaks).
- Ridge přes delší validation window (např. 2015-2024 = 120 bodů) místo 24 — snížení overfit rizika.
- Interaction features: `bull_strength × n_articles_carry` pro zachycení concentration efektu.

## Artifacts

V `cocoaArticles/lstm_forecast/artifacts/`:

- `bilstm_forecast_2025_2026.csv` — hlavní výstup: actual, bilstm_prediction, text_correction, combined_prediction
- `bilstm_validation_forecasts.csv` — validation forecasts 2023-2024
- `monthly_text_features.csv` — článkové features 2022-01 → 2026-09
- `ridge_coefficients.csv` — ridge coefs + scaler statistics
- `evaluation_metrics.json` — RMSE/SMAPE/MAE/directional
- `forecast_paths.png` — graf tří cest + train tail
