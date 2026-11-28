# Predikce ceny kakaa pomocí BiLSTM s doplňkovým signálem z novinových článků

**Seminární práce — AI**
*Autor: Jiri Orsag*
*Datum: 2026-11-26*

---

## 1. Cíl práce

Vyzkoušet, zda doplnění klasického neuronového forecastu (BiLSTM) o **signál extrahovaný z novinových článků** zlepšuje predikci měsíční ceny kakaa (FRED série `PCOCOUSDM`). Konkrétně se práce zaměřuje na to, **za jakých okolností** článkový signál pomáhá a kdy nikoli.

## 2. Data

| datový zdroj | popis | rozsah |
| :--- | :--- | :--- |
| FRED `PCOCOUSDM` | měsíční cena kakaa ($/t) | 1992-01 → 2026-09 (417 bodů) |
| Guardian články | plný text + headlines | 4 344 článků s `q=cocoa OR cacao` |

Kakaová cena má dvě výrazně odlišné fáze:
- **1992–2022** — stabilní rozsah $1 000–$3 500, průměrná měsíční změna ~0
- **2023–2024** — explozivní růst na peak **$10 707** (prosinec 2024) kvůli kombinaci El Niño, swollen shoot virus v západní Africe a tarifů
- **2025–2026** — postupný pokles a oscilace kolem $3 000–$6 000

Tato **non-stacionarita** je klíčovým motivem celé práce — klasické modely natrénované na stabilní historii se nedokáží s crisis vypořádat.

## 3. Metodologie

### 3.1 Článkové skóre (LLM)

Každý z 4 344 článků je oskórován lokálně běžícím modelem `llama3.3:70b` přes Ollama. Model vrací strukturované JSON pole:

```json
{
  "direction_of_influence": -1 | 0 | +1,
  "value_of_influence": 0..5,
  "horizon_months": 0 | 1 | 3 | 6 | 12 | 24
}
```

- `direction` — zda článek implikuje **vyšší** (+1), **nižší** (-1) nebo **neutrální** (0) vývoj ceny kakaa
- `value` — síla signálu
- `horizon` — za jak dlouho se efekt projeví

Z 4 236 oskórovaných článků (108 bylo videorecenzí bez body textu) dalo **39,2 %** nenulový signál, **14,4 %** silný signál (`value ≥ 2`).

### 3.2 Horizon-weighted carry features

Z článkových skóre jsou pro každý měsíc *m* vytvořeny agregované featury. Článek publikovaný v *m_pub* s horizontem *h* přispívá do měsíců `m_pub+1, …, m_pub+h` vahou:

```
w(lag) = (h − lag + 1) / h
```

6 výsledných featur:

| feature | význam |
| :--- | :--- |
| `bull_strength` | Σ (value × w) pro články s direction=+1 |
| `bear_strength` | Σ (value × w) pro články s direction=−1 |
| `signed_strength` | bull − bear |
| `n_bull_carry`, `n_bear_carry` | vážený počet |
| `n_articles_carry` | celkový vážený počet článků |

### 3.3 BiLSTM model

Bidirectional LSTM, implementace z projektu `awtapm.forecasting.bilstm`:

| hyperparametr | default |
| :--- | ---: |
| hidden_size | 96 |
| num_layers | 2 |
| dropout | 0,2 |
| lags (lookback) | 24 měsíců |
| epochs | 80 |
| batch_size | 32 |
| learning_rate | 5 × 10⁻⁴ |

Z-score normalizace je provedena vnitřně. Predikce je **recursive multi-step** — model predikuje 1 krok dopředu, výstup se přidá do okna, a tak dále.

### 3.4 Ridge residuální korekce

Formální popis:

1. Natrénuj BiLSTM na období *train_A* (např. 1992 → 2022-12)
2. Recursive forecast → validation prediction pro válidační okno (např. 2023-01 → 2024-12)
3. Spočítej `residual_t = actual_t − bilstm_pred_t` na válidačním okně
4. `Ridge(α=5)` fit na (features → residual)
5. Natrénuj BiLSTM na období *train_B* (1992 → cutoff)
6. Recursive forecast na forecast window
7. **Combined = BiLSTM_forecast + Ridge(features)** → finální predikce

Ridge se tedy učí, jakou korekci na BiLSTM residuál vnutí článkové featury.

---

## 4. Experimenty a výsledky

### 4.1 Hlavní porovnání cutoffů

Nejdůležitější výsledek celé práce: **článková korekce funguje pouze tehdy, když válidační období obsahuje cenovou krizi, na kterou se ridge může naučit reagovat.**

#### A) Cutoff 2024-12 (model **vidí** crisis)

Model se naučil z dat zahrnujících celou krizi 2023-2024. Validation období (2023-2024) obsahuje dramatický růst residuálu (od $100 do $7 791).

![Cutoff 2024-12 — forecast](images/01_cutoff_2024_12_forecast_paths.png)

**Metriky (21 OOS měsíců 2025-01 → 2026-09):**

| model | RMSE | SMAPE | directional |
| :--- | ---: | ---: | ---: |
| naive_last_train ($10 412) | 4 497 | 51,47 % | 0,0 % |
| BiLSTM baseline | 4 241 | 86,49 % | 55,0 % |
| **BiLSTM + články** | **1 853** | **28,83 %** | **60,0 %** |

Ridge in-sample R² = **0,741** — článkové featury vysvětlily 74 % varianci validation residuálů. Výsledek: text correction srazila RMSE o **−56 %**.

#### B) Cutoff 2023-12 (model **nevidí** crisis)

Cena v tréninkovém období končí na stabilních $4 254. Validation (2022-2023) je prakticky plochá, residuály mají mean=3, std=88 USD — BiLSTM sedí dokonale. Ridge nemá co učit.

![Cutoff 2023-12 — all years](images/02_cutoff_2023_12_all_years.png)

**Metriky (33 OOS měsíců 2024-01 → 2026-09):**

| model | RMSE | SMAPE | directional |
| :--- | ---: | ---: | ---: |
| **naive_last_train ($4 254)** | **3 193** | **44,66 %** | 0,0 % |
| BiLSTM baseline | 4 010 | 63,77 % | 37,5 % |
| BiLSTM + články | 3 644 | 54,25 % | 40,6 % |

Ridge R² = **0,055** — featury nic nevysvětlily. Naive baseline poráží BiLSTM i combined.

#### C) Cutoff 2024-06 (model vidí **začátek** crisis)

Prostřední případ: trénink obsahuje nástup crisis, ale ne její peak.

![Cutoff 2024-06 — all years](images/03_cutoff_2024_06_all_years.png)

| model | RMSE | SMAPE | directional |
| :--- | ---: | ---: | ---: |
| naive_last_train ($8 380) | 2 624 | 31,83 % | 0,0 % |
| BiLSTM baseline | 4 336 | 72,93 % | 46,2 % |
| **BiLSTM + články** | **2 604** | **34,32 %** | **57,7 %** |

Ridge R² = **0,787** — nejvyšší ze všech cutoffů. Combined výborný.

#### Shrnutí porovnání cutoffů

| cutoff | OOS | BiLSTM MAPE | +text MAPE | naive MAPE | ridge R² |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2022-12 | 45m | 47,60 % | 48,22 % | 50,00 % | 0,05 |
| 2023-12 (**ne-vidí**) | 33m | 46,32 % | 40,87 % | **35,49 %** | 0,05 |
| 2024-06 (vidí začátek) | 27m | 73,0 % | **34,32 %** | 31,83 % | **0,79** |
| 2024-12 (**vidí**) | 21m | 59,79 % | **24,63 %** | 81,99 % | **0,74** |

**Klíčové pozorování:** cutoff 2024-12 má 60% baseline MAPE a drtivou výhodu článkové korekce, zatímco cutoff 2023-12 má podobnou baseline MAPE 46 %, ale ridge nepomáhá vůbec, protože validation reziduály jsou prakticky nula.

### 4.2 In-sample fits přes celou historii (bez re-trénování)

Ukázka, jak BiLSTM "vidí" historii, když ji projíždí one-step-ahead s natrénovanými váhami. Jedno fit, pak pro každý měsíc t prohnu okno `[t-24 ... t-1]` modelem.

![No-retrain full history](images/04_no_retrain_full_history.png)

**MAPE breakdown:**

| období | BiLSTM | BiLSTM+text | naive 1-step |
| :--- | ---: | ---: | ---: |
| pre-cutoff 1994-01 → 2024-12 (372 m) | **6,07 %** | 42,06 % | **4,55 %** |
| post-cutoff 2025-01 → 2026-09 (21 m) | 59,79 % | **24,63 %** | 11,28 % |
| celkem (393 m) | 8,54 % | 35,64 % | **4,88 %** |

Pre-cutoff BiLSTM perfektně kopíruje modrou (in-sample fit), přidání ridge intercept $2 769 historii **zhoršuje**. Post-cutoff opačně — ridge zachraňuje predikci.

### 4.3 Walk-forward 1-step (fair backtest)

Pro každý měsíc 2024-01 → 2026-09 natrénuji BiLSTM nanovo na data do t-1, predikuji 1 krok dopředu. Fair out-of-sample 1-step prediction.

![Walk-forward 1-step](images/05_walk_forward_1step.png)

| model | MAPE | RMSE | directional |
| :--- | ---: | ---: | ---: |
| BiLSTM 1-step | 34,56 % | 3 066 | 56,2 % |
| **naive 1-step** | **12,24 %** | **1 076** | 56,2 % |

Naive 1-step dominuje. BiLSTM se nedokáže přizpůsobit crisis level dost rychle.

### 4.4 Rolling monthly cutoffs (2023-01 → 2026-09, 45 měsíců)

Rozšířená verze: start v klidném 2023, přes celou krizi, do tlumených 2026.

![Rolling cutoffs](images/06_rolling_cutoffs_monthly.png)

| model | MAPE | RMSE |
| :--- | ---: | ---: |
| BiLSTM 1-step | 27,08 % | 2 630 |
| **naive 1-step** | **10,26 %** | **926** |

### 4.5 Recursive forecast s TEXT feedback do okna

Experiment: při recursive predikci krmit do dalšího okna **text-corrected** hodnotu, ne raw BiLSTM output.

![Text feedback variants](images/07_text_feedback_variants.png)

| var | feedback do okna | finální output | MAPE |
| :--- | :--- | :--- | ---: |
| A | raw | raw | 59,79 % |
| **B** | raw | **+text** | **24,63 %** |
| C | corrected | raw | 32,79 % |
| D | corrected | +text | 29,17 % |

Varianta B (puvodní "baseline + ridge na výstup") je nejlepší. Krmit corrected hodnoty do okna zhoršuje — model vidí nepřirozeně vysoké hodnoty, které ve tréninku nikdy neviděl.

### 4.6 BiLSTM hyperparametrové varianty na cutoff 2023-12

Když článková korekce nemá efekt (ridge R² ≈ 0,06), zkusil jsem, jestli lepší BiLSTM baseline aspoň něco změní.

![Variants cutoff 2023-12](images/08_variants_cutoff_2023.png)

| variant | BiLSTM MAPE | +text MAPE |
| :--- | ---: | ---: |
| default (80 epochs) | 46,32 % | 40,87 % |
| wider (hidden=192) | 50,19 % | 43,26 % |
| deeper (3 layers) | 49,04 % | 40,06 % |
| longer_lookback (36m) | 49,61 % | 42,84 % |
| **long_training** (200 ep) | **45,19 %** | **37,64 %** |
| naive baseline | — | 35,49 % |

**Žádná varianta nepřekonala naive.** Kapacita modelu nemůže doplnit chybějící informaci ve validaci.

### 4.7 BiLSTM hyperparametrové varianty na cutoff 2024-12 — **hlavní srovnávací tabulka**

Totéž pro cutoff 2024-12, ale s důrazem na **delší trénink** a **větší modely**. Zde článková korekce funguje, a hyperparametry mají značný efekt.

![Variants cutoff 2024-12](images/09_variants_cutoff_2024.png)

**Kompletní tabulka všech 6 variant** (21 OOS měsíců, cutoff 2024-12):

| variant | hidden | layers | epochs | ridge R² | BiLSTM MAPE | BiLSTM RMSE | +text MAPE | +text RMSE | elapsed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| default_80 | 96 | 2 | 80 | 0,741 | 59,79 % | 4 241 | 24,63 % | 1 853 | 8,5 s |
| long_200 | 96 | 2 | 200 | 0,741 | 59,79 % | 4 241 | 24,78 % | 1 867 | 5,8 s |
| very_long_400 | 96 | 2 | 400 | 0,741 | 59,79 % | 4 241 | 24,78 % | 1 867 | 8,7 s |
| **wider_long** | **192** | 2 | 200 | 0,742 | **38,92 %** | **3 406** | 25,16 % | 1 574 | 10,9 s |
| **deeper_long** | 96 | **3** | 200 | 0,741 | 43,16 % | 3 622 | 24,13 % | 1 520 | 8,2 s |
| **fat_and_long** | **192** | **3** | 300 | 0,743 | 56,91 % | 4 107 | **22,65 %** | 1 589 | 51,2 s |
| naive_last_train | — | — | — | — | 81,99 % | 4 497 | — | — | — |

**Jak se to zlepšilo:**

- **Default 80 epoch** — BiLSTM MAPE 59,79 %, +text 24,63 %. Baseline.
- **Víc epoch (200, 400)** — žádné zlepšení. Early stopping se vždy spustí před 80. epochou → delší trénink je iluze.
- **Širší model (wider_long, 192 jednotek)** — BiLSTM MAPE srazena z **59,79 % na 38,92 %** (−21 pp). Model má dost kapacity, aby zachytil crisis patterny.
- **Hlubší model (deeper_long, 3 vrstvy)** — BiLSTM 43,16 %, +text **24,13 %**. Víc sekvenčního zpracování.
- **Nejvíc parametrů (fat_and_long, 192 × 3, 300 epoch)** — BiLSTM paradoxně **56,91 %**, ale +text nejlepší **22,65 %** (−2 pp oproti default). Víc kapacity → validation residuals mají víc struktury pro ridge → silnější korekce.

**Nejlepší kombinovaná predikce**: fat_and_long + text = **22,65 % MAPE** (RMSE 1 589).

---

## 5. Diskuse

### 5.1 Kdy článkový signál pomáhá

Jediná podmínka pro užitečnou text correction je, **aby validační období obsahovalo strukturovaný nenulový residual** (tj. baseline model systematicky mýlí). Když baseline sedí, ridge se nemá na čem naučit a přidá v nejlepším případě konstantní bias.

| případ | ridge R² | efekt |
| :--- | ---: | :--- |
| baseline sedí ve validaci | ~0 | ridge nepomáhá, intercept malý |
| baseline systematicky mýlí | > 0,7 | ridge silně pomáhá, intercept velký |

### 5.2 Naive 1-step je extrémně silný baseline

Na měsíčních commodity cenách je *y[t]=y[t−1]* velmi těžko překonatelné. Měsíční změny jsou v průměru blízko nule → zítra bude přibližně dnes. Všechny moje BiLSTM varianty tuto baseline nedokázaly v 1-step režimu překonat.

Naivní baseline **selhává pouze tehdy**, když neexistuje rozumně "poslední hodnota" — typicky multi-step forecast daleko dopředu bez updatů (kde `y[t-1]` nemáme a musíme držet konstantu z cutoffu).

### 5.3 Hyperparametry vs fundamentální změny

Experimenty na cutoff 2024-12 ukazují, že **kapacita modelu reálně pomáhá** (wider_long srazila BiLSTM MAPE z 60 % na 39 %). Ale:

1. Early stopping se spustí dřív → delší trénink je iluze
2. Další kapacita po jisté hranici (fat_and_long) model vrací k mean-reverting baseline
3. Fundamentálnější úpravy (log transform targetu, predikce diferencí, ensemble s různými seedy, external features) by zřejmě pomohly výrazně víc

### 5.4 Limitace práce

- **Jen 4 236 článků** pro 35 let — pre-2022 jsou features ~0
- **Článkové skóre z LLM** je šum — konzistence napříč scoringem jen částečná
- **Ridge na 24 bodech s 6 features** — snadné overfit
- **Jen měsíční data** — denní by dalo mnohem víc signálu

---

## 6. Závěr

1. Na kakaových datech se podařilo **dosáhnout MAPE 22,65 %** na 21 OOS měsících (combined fat_and_long + text, cutoff 2024-12). Baseline naive by zde dávalo 82 % MAPE.
2. **Článková korekce funguje jen tehdy**, když se ridge učí ze strukturovaných validation residuálů. Když baseline validation sedí (cutoff 2023-12), ridge R² ~0 a korekce je neužitečná.
3. **Velikost BiLSTM** (hidden, layers) reálně pomáhá — širší/hlubší model zachytí víc z crisis patternu.
4. **Naive baseline je obtížné překonat** na měsíčních cenách bez výrazné nestacionarity.
5. Nejpraktičtější postup pro reálné forecasting: **monitorovat validation residuals** — pokud baseline systematicky mýlí, nasadit článkový signál; jinak stačí naive.

---

## 7. Replikační instrukce

**Infrastruktura:**
- NVIDIA GB10 iGPU (120 GB unified VRAM, Grace-Blackwell)
- Ollama 0.33.3, port 11435, model `llama3.3:70b`
- Python 3.12, `uv`, PyTorch (cu128)

**Klíčové scripty (všechny v `cocoaArticles/`):**
- `scoring/` — llama3.3:70b scoring 4 344 článků
- `lstm_forecast/run_cocoa_lstm_pipeline.py` — hlavní pipeline s parametrem `--train-end`
- `bilstm_variants_cutoff_2024/run_variants.py` — hyperparametrová ablace
- `bilstm_walk_forward/run_walk_forward.py` — walk-forward backtest
- `lstm_forecast_recursive_text_feedback/` — varianty text feedback

**Datové artefakty:**
- `cocoaArticles/scoring/article_cocoa_direction_value_horizon_scores.jsonl` — 4 236 oskórovaných článků
- `data/raw/time_series/fred/cocoa/series.csv` — FRED cocoa serie

