# BiLSTM And Text Prediction Combination

Tato složka obsahuje pipeline, která spojuje:

- `BiLSTM` predikci Brent časové řady
- `Llama` scoring headline textu článků
- malý korekční model nad reziduem `actual - bilstm_prediction`

## Co pipeline dělá

1. Vezme raw Guardian články z `onlyOne/articles/articles.jsonl`.
2. Odfiltruje nečlánkové typy a URL duplicity.
3. Použije keyword gate, aby rovnou přeskočila články, které jsou zjevně mimo oil / energy téma.
4. Pro kandidátní headline zavolá lokální Llama model přes `Ollama`.
5. Llama vrátí strukturované atributy:
   - `relevance_to_oil`
   - `supply_risk`
   - `demand_risk`
   - `geopolitical_tension`
   - `opec_signal`
   - `shipping_disruption`
   - `sanctions_signal`
   - `usd_macro_pressure`
   - `expected_1m_direction_for_brent`
   - `confidence`
6. Atributy se agregují po měsících.
7. Z existujícího nejlepšího `BiLSTM` configu se dopočítají baseline predikce pro:
   - validation
   - test
8. Ridge residual model se natrénuje na validation měsících.
9. Finální predikce je:

```text
combined_prediction = bilstm_prediction + text_correction
```

## Skripty

- `score_headlines_with_llama.py`
  - udělá headline scoring přes lokální Ollama
- `combine_bilstm_and_text_predictions.py`
  - spojí headline feature s BiLSTM baseline
- `run_pipeline.py`
  - pustí oba kroky za sebou
- `core.py`
  - sdílené helpery

## Předpoklady

- běžící `Ollama` server
- lokálně dostupný Llama model, např.:

```powershell
ollama pull llama3.2:3b
```

- hotové BiLSTM artefakty v:

`onlyOne/onlyOne/bilstm_gpu/summary.json`

## Doporučené spuštění

```powershell
.venv\Scripts\python.exe onlyOne\bilstmandtextpredictioncombination\run_pipeline.py --resume-scores
```

## Výstupy

Pipeline ukládá do:

`onlyOne/bilstmandtextpredictioncombination/artifacts/`

Hlavní soubory:

- `headline_attribute_scores.jsonl`
- `headline_attribute_scores_summary.json`
- `monthly_text_feature_summary.csv`
- `combined_validation_predictions.csv`
- `combined_test_predictions.csv`
- `combined_validation_diagnostics.csv`
- `combined_test_diagnostics.csv`
- `text_correction_coefficients.csv`
- `combination_summary.json`
- `combination_summary.md`
- `headline_scoring.log`
- `combination.log`

## Hlavní prediction file

`combined_test_predictions.csv` obsahuje:

- `date`
- `actual_value`
- `bilstm_prediction`
- `combined_prediction`

To je ten hlavní výstup, který jsi chtěl.
