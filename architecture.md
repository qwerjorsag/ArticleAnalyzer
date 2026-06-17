# Architektura projektu

## Cil projektu

Projekt bude sbirat dva hlavni typy dat:

1. Casove rady z FRED a dalsich zdroju.
2. Textova data z novinovych clanku, tweetu a podobnych zdroju.

Nad temito daty pobezi dve analyticke vrstvy:

1. Predikce casovych rad bez textoveho kontextu.
2. LLM vrstva, ktera z textu vytezi udalosti, urci jejich mozny dopad na komodity a tento dopad promitne do predikce.

Cilem je oddelit:

- sber dat,
- normalizaci a ukladani,
- feature engineering,
- modelovani,
- LLM interpretaci udalosti,
- prezentaci vysledku.

Takove rozdeleni je dulezite, protoze scraping, NLP a forecasting maji odlisne naroky na zmeny, testovani i provoz.

## Doporucene principy

- Kazda cast pipeline musi mit jasny vstup a vystup.
- Raw data nikdy neprepisovat, pouze pridavat nove verze.
- LLM vystup ukladat jako strukturovana data, ne jen jako volny text.
- Predikcni vrstva musi umet bezet i bez clanku.
- LLM vrstva musi byt nadstavba, ne zavislost pro zakladni forecast.
- Kazdy provider scraperu musi implementovat stejne rozhrani.
- Kazdy krok pipeline musi byt znovu spustitelny samostatne.

## Vysoka uroven systemu

System rozdel na 6 logickych vrstev:

1. `ingestion`
   Stahovani dat z externich zdroju.

2. `storage`
   Ukladani raw, normalized a feature-ready dat.

3. `processing`
   Cisteni, deduplikace, enrichovani a prevod do internich schemat.

4. `forecasting`
   Modely casovych rad a scenare predikce.

5. `llm`
   Extrakce udalosti z clanku, klasifikace dopadu a generovani vysvetleni.

6. `orchestration`
   Spousteni pipeline, planovani jobu a audit behu.

## Doporucena struktura projektu

```text
AutomatedWebscrapeTSArticlesPredictionMachine/
- architecture.md
- pyproject.toml
- README.md
- .env.example
- data/
  - raw/
    - time_series/
    - text/
  - normalized/
    - time_series/
    - text/
  - curated/
    - events/
    - features/
    - forecasts/
  - artifacts/
    - models/
    - prompts/
    - reports/
- notebooks/
- scripts/
  - run_time_series_ingestion.py
  - run_text_ingestion.py
  - run_text_processing.py
  - run_event_extraction.py
  - run_feature_build.py
  - run_forecast.py
- src/
  - awtapm/
    - __init__.py
    - config/
      - settings.py
      - providers.yaml
    - common/
      - logging.py
      - enums.py
      - utils.py
      - time.py
    - schemas/
      - time_series.py
      - article.py
      - event.py
      - commodity.py
      - forecast.py
    - ingestion/
      - base.py
      - time_series/
        - service.py
        - providers/
          - fred.py
          - other_source.py
      - text/
        - service.py
        - providers/
          - news.py
          - rss.py
          - twitter.py
    - storage/
      - filesystem.py
      - database.py
      - repository_time_series.py
      - repository_articles.py
      - repository_events.py
      - repository_forecasts.py
    - processing/
      - text/
        - cleaner.py
        - deduplicator.py
        - language.py
        - relevance.py
        - chunking.py
      - time_series/
        - align.py
        - resample.py
        - validate.py
        - fill_missing.py
      - feature_engineering/
        - time_features.py
        - rolling_stats.py
        - event_features.py
        - sentiment_features.py
    - llm/
      - client.py
      - prompts/
        - extract_event.txt
        - score_impact.txt
        - explain_forecast.txt
      - extraction/
        - event_extractor.py
        - impact_classifier.py
        - commodity_linker.py
      - validation/
        - schema_validation.py
        - confidence_rules.py
      - explanation/
        - forecast_explainer.py
    - forecasting/
      - datasets.py
      - baseline.py
      - event_aware.py
      - trainer.py
      - predictor.py
      - evaluator.py
      - scenarios.py
    - orchestration/
      - jobs.py
      - pipeline.py
      - run_registry.py
    - api/
      - app.py
      - routes_forecasts.py
      - routes_articles.py
      - routes_events.py
- tests/
  - unit/
  - integration/
  - fixtures/
```

## Proc takto

### 1. `ingestion`

Sem patri jen ziskani dat z internetu nebo API.

- `time_series/providers/fred.py`
  bude umet stahnout konkretni serii nebo sadu serii z FRED.
- `text/providers/news.py`
  bude umet stahnout clanek, metadata, URL, publish time a obsah.
- `text/providers/twitter.py`
  bude umet stahnout tweet, autora, cas, engagement a pripadny thread context.

Tahle vrstva nesmi resit forecasting ani LLM interpretaci. Ma jen dodat data do interniho formatu.

### 2. `schemas`

Bez pevnych schemat se projekt casem rozpadne. Doporucuji hned od zacatku zavest centralni datove modely, napriklad pres `pydantic`.

Zakladni entity:

- `TimeSeriesPoint`
- `TimeSeriesMeta`
- `Article`
- `Tweet`
- `ExtractedEvent`
- `CommodityImpact`
- `ForecastResult`

Tohle je zasadni hlavne pro LLM cast, protoze vystup modelu musi projit validaci do presneho JSON schematu.

### 3. `storage`

Pro tenhle typ projektu doporucuji kombinaci:

- soubory pro raw data,
- databazi pro metadata a rychle dotazy,
- soubory nebo tabulky pro feature-ready datasety.

Prakticky start:

- `data/raw/...`
  ukladat puvodni JSON, HTML, CSV nebo text.
- `SQLite` nebo `PostgreSQL`
  ukladat clanky, eventy, metadata scraperu, job runs a indexy.
- `Parquet`
  ukladat normalizovane casove rady a feature tables.

Pokud chces zacit jednoduse, startuj s:

- `raw` soubory na disku,
- `SQLite` pro metadata,
- `Parquet` pro analyticka data.

Pozdeji lze prejit na `PostgreSQL`.

### 4. `processing`

Tady probiha transformace raw dat do pouzitelne podoby.

Pro text:

- vycisteni HTML,
- odstraneni duplicit,
- detekce jazyka,
- filtrovani nerelevantnich textu,
- rozdeleni delsich textu na chunky pro LLM.

Pro casove rady:

- sjednoceni timezone,
- resampling,
- kontrola chybejicich hodnot,
- validace frekvence,
- sjednoceni nazvu serii a jednotek.

### 5. `llm`

Tohle je samostatna business vrstva. Nedavej prompt logiku primo do scraperu ani forecast modulu.

LLM pipeline by mela mit minimalne tyto kroky:

1. Z textu identifikovat udalost nebo vice udalosti.
2. Rozhodnout, zda je udalost relevantni pro sledovane komodity.
3. Pro kazdou relevantni udalost urcit:
   - smer dopadu,
   - silu dopadu,
   - casovy horizont,
   - dotcene komodity,
   - duvod vazby.
4. Vratit strukturovany JSON.
5. Validovat vystup pravidly a pripadne ho odmitnout nebo oznacit nizkou duverou.

### 6. `forecasting`

Forecasting vrstva by mela umet alespon dva rezimy:

1. `baseline forecast`
   Predikce pouze z historicke casove rady a klasickych feature.

2. `event-aware forecast`
   Predikce rozsirenna o event features odvozene z clanku a tweetu.

To je dulezite, protoze tim oddelis skutecny prinos textoveho signalu od sumu.

## Navrh datovych toku

### Tok A: casove rady

1. Scraper stahne data z FRED nebo jineho zdroje.
2. Raw odpoved se ulozi do `data/raw/time_series/...`.
3. Parser ji prevede na interni schema.
4. Normalizovana data se ulozi do `data/normalized/time_series/...`.
5. Feature builder vytvori lagy, rolling statistiky a dalsi numericke feature.
6. Forecast modul trenuje a predikuje.

### Tok B: clanky a tweety

1. Scraper stahne clanek nebo tweet.
2. Raw obsah a metadata se ulozi do `data/raw/text/...`.
3. Text cleaner odstrani HTML, navigaci, boilerplate a duplicity.
4. Normalizovany text se ulozi do `data/normalized/text/...`.
5. Relevance filtr vybere texty, ktere stoji za LLM zpracovani.
6. LLM extrahuje udalosti a dopady.
7. Eventy se ulozi do `data/curated/events/...` a zaroven do DB.

### Tok C: event-aware forecasting

1. Historicka casova rada se nacte z curated datasetu.
2. Pro stejnou komoditu se nactou relevantni eventy.
3. Eventy se prevedou na numericke feature.
4. Model vytvori:
   - baseline forecast,
   - forecast s eventy,
   - rozdilove vysvetleni.
5. LLM nebo pravidlova vrstva pripravi textove oduvodneni zmeny predikce.

## Jak modelovat event z clanku

Klicove je mit jednotny event model. Doporucena pole:

```json
{
  "event_id": "uuid",
  "source_type": "news|tweet",
  "source_id": "string",
  "title": "string",
  "event_time": "2026-04-26T18:30:00Z",
  "detected_at": "2026-04-26T18:31:12Z",
  "summary": "string",
  "event_type": "geopolitical|supply_shock|sanctions|macro|weather|policy",
  "confidence": 0.0,
  "impacts": [
    {
      "commodity": "crude_oil",
      "direction": "up|down|uncertain",
      "magnitude": "low|medium|high",
      "horizon": "intraday|days|weeks|months",
      "score": 0.0,
      "reasoning": "string"
    }
  ]
}
```

Poznamky:

- `direction`
  rika smer ocekavaneho dopadu.
- `magnitude`
  je kvalitativni skala.
- `score`
  je ciselna intenzita vhodna pro feature engineering.
- `reasoning`
  ukladej, ale oddelene od numeric feature.

## Jak promitnout clanky do casove rady

Tohle je dulezity krok. LLM nesmi primo "hadat cenu". Ma dodat strukturovany signal, ktery se prevede do feature.

Priklad prevodu eventu do feature:

- `oil_event_count_24h`
- `oil_positive_impact_score_24h`
- `oil_negative_impact_score_24h`
- `oil_geopolitical_score_7d`
- `oil_supply_shock_score_7d`
- `oil_event_recency_hours`
- `oil_high_impact_event_flag`

Pro kazdou komoditu si vyrob agregace pres vice horizontu:

- poslednich 6 hodin,
- 24 hodin,
- 3 dny,
- 7 dni,
- 30 dni.

Tim ziskas event-aware dataset, ktery uz forecasting model umi normalne zpracovat.

## Doporucene rozhrani mezi moduly

### Ingestion provider

Kazdy provider by mel mit podobne API:

```python
class BaseIngestionProvider(Protocol):
    def fetch(self, **kwargs) -> list[dict]:
        ...
```

### Text event extractor

```python
class EventExtractor(Protocol):
    def extract(self, document: Article) -> list[ExtractedEvent]:
        ...
```

### Forecast model

```python
class ForecastModel(Protocol):
    def fit(self, dataset) -> None:
        ...

    def predict(self, horizon: int):
        ...
```

## Doporucene datove uloziste podle vrstvy

### Raw data

- format: `json`, `html`, `csv`, `txt`
- duvod: audit a moznost reprocessingu

### Normalized data

- format: `parquet`
- duvod: rychlost a prace s tabulkovymi daty

### Metadata a registry

- format: `sqlite` na zacatek
- tabulky:
  - `scrape_runs`
  - `sources`
  - `articles`
  - `tweets`
  - `events`
  - `forecast_runs`
  - `model_registry`

### Model artifacts

- format: soubory na disku
- obsah:
  - serializovane modely,
  - config experimentu,
  - metriky,
  - prompt verze,
  - validacni reporty

## Doporucena logika behu

Rozdel behy na samostatne joby:

1. `ingest_time_series`
2. `ingest_text`
3. `process_text`
4. `extract_events`
5. `build_features`
6. `train_forecast_models`
7. `run_forecast`
8. `generate_explanations`

Kazdy job by mel:

- mit vlastni config,
- logovat start, konec a chyby,
- umet bezet samostatne,
- zapisovat `run_id`,
- ukladat artefakty a metriky.

Na zacatek staci jednoduchy orchestrator pres Python CLI nebo `cron`. Pokud projekt poroste, prejdi na `Prefect`, `Dagster` nebo `Airflow`.

## Doporucene rozdeleni na implementacni faze

### Faze 1: zaklad datove platformy

- zalozit `src/` strukturu,
- pridat config,
- pridat logging,
- pridat schemata,
- pridat filesystem storage,
- pridat SQLite repository vrstvu.

### Faze 2: ingest casovych rad

- implementovat FRED provider,
- ukladat raw a normalized series,
- validovat frekvenci a datumy,
- vytvorit prvni baseline forecasting dataset.

### Faze 3: ingest clanku a tweetu

- implementovat 1-2 zdroje clanku,
- pridat text cleaning a deduplikaci,
- ukladat metadata a plny text,
- zprovoznit relevance filtr.

### Faze 4: LLM extrakce eventu

- navrhnout JSON schema,
- pripravit prompt pro extrakci,
- pridat validaci vystupu,
- ukladat eventy do DB a curated layer.

### Faze 5: event-aware forecasting

- prevest eventy na feature,
- porovnat baseline vs event-aware model,
- ukladat forecast vysledky a vysvetleni.

### Faze 6: API nebo dashboard

- endpoint na posledni forecast,
- endpoint na eventy pro komoditu,
- endpoint na srovnani forecastu pred a po clancich.

## Co bych nedelal v prvni verzi

- Nespojoval scraping, NLP a forecasting do jedne tridy nebo skriptu.
- Nedaval prompty natvrdo do business logiky.
- Neukladal jen finalni LLM text bez strukturovaneho JSON.
- Nespolahal se ciste na LLM bez baseline modelu.
- Nezacinal s prilis slozitou distribuovanou architekturou.

## Doporuceny minimalni MVP scope

Pokud chces rychle funkcni prvni verzi, drzel bych rozsah takto:

1. Jeden zdroj casovych rad: FRED.
2. Jeden zdroj textu: RSS nebo konkretni news web.
3. Jedna nebo dve komodity: napriklad ropa a zlato.
4. Jednoduchy baseline model.
5. Jednoduchy LLM extractor do JSON.
6. Jednoduche porovnani:
   - forecast bez clanku,
   - forecast s event features,
   - textove vysvetleni zmeny.

## Otevrene otazky

Tyto body bude dobre rozhodnout driv, nez zacne implementace:

- Budes chtit ciste souborovy storage, nebo rovnou databazi?
- Jake presne zdroje clanku a tweetu chces pouzit?
- Jake komodity budou v prvni verzi prioritni?
- Jaky forecast horizon je dulezity: hodiny, dny, tydny?
- Ma byt system batch, nebo skoro real-time?
- Chces spis vyzkumny projekt, nebo neco pripraveneho pro produkci?

## Doporuceni pro start

Za me je nejlepsi zacit s touto kostrou:

- `ingestion`
- `schemas`
- `storage`
- `processing`
- `forecasting`
- `llm`

Prvni implementace by mela overit tento konkretni use case:

1. stahnout cenu ropy z FRED,
2. stahnout relevantni clanek,
3. vytezit event typu geopoliticky sok,
4. prevest ho na feature,
5. porovnat baseline forecast a forecast s eventem,
6. ulozit i strucne vysvetleni proc se predikce zmenila.

Tim si overis spravnost cele architektury driv, nez zacnes pridavat dalsi zdroje a slozitejsi modely.
