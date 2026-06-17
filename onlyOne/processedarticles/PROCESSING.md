# Processed Articles Workflow

Tento dokument popisuje, co se děje s Guardian články při zpracování do `onlyOne/processedarticles`.

## Vstup

Zdrojový soubor:

- `onlyOne/articles/articles.jsonl`

Hlavní processing script:

- `onlyOne/processedarticles/process_articles.py`

## Co processing dělá

Processing běží po řádcích nad JSONL a pro každý článek provede tyto kroky:

1. Načte jeden JSON záznam.
2. Zjistí `type` a `web_url`.
3. Vyhodí článek, pokud je v zakázaných typech.
4. Vyhodí článek, pokud už byla stejná `web_url` jednou zpracována.
5. Aplikuje stop-word removal na textová pole.
6. Odstraní vybraná metadata a původní nepotřebná pole.
7. Uloží výsledek do nového `JSONL` i `CSV`.
8. Zapíše souhrn do `processing_summary.json`.

## Filtrované typy článků

Tyto typy se úplně zahazují:

- `video`
- `liveblog`
- `gallery`
- `picture`
- `audio`
- `interactive`

## Deduplikace

Deduplikace je podle:

- `web_url`

Platí:

- první výskyt URL se ponechá
- další výskyty stejné URL se odstraní

## Stop-word removal

Stop-word removal se aplikuje na tato pole:

- `headline`
- `trail_text`
- `body_text`

Používá se:

- `sklearn.feature_extraction.text.ENGLISH_STOP_WORDS`

Tokenizace je přes regex:

- `[A-Za-z]+(?:'[A-Za-z]+)?`

Chování:

- `headline` se přepíše na očištěnou verzi
- `trail_text` se přepíše na očištěnou verzi
- `body_text` se neponechává
- místo něj vznikne `body_text_processed`

## Pole, která se odstraňují

Processing zahazuje tato pole:

- `id`
- `web_url`
- `web_title`
- `thumbnail`
- `type`
- `section_id`
- `section_name`
- `api_url`
- `pillar_name`
- `body_text`
- `headline_original`
- `trail_text_original`
- `body_text_original`

## Pole, která zůstávají ve processed výstupu

Ve výsledném processed záznamu zůstávají:

- `headline`
- `trail_text`
- `byline`
- `wordcount`
- `last_modified`
- `web_publication_date`
- `body_text_processed`

## Výstupy processingu

Processing vytváří:

- `onlyOne/processedarticles/articles.jsonl`
- `onlyOne/processedarticles/articles.csv`
- `onlyOne/processedarticles/processing_summary.json`

`processing_summary.json` obsahuje hlavně:

- počet vstupních záznamů
- počet ponechaných záznamů
- počet odfiltrovaných typů
- počet odstraněných duplicitních URL
- seznam odstraněných polí
- počet tokenů před a po stop-word removal
- rozdělení typů před a po filtraci

## Analýza processed souboru

Analýza se dělá skriptem:

- `onlyOne/processedarticles/analyze_processed_articles.py`

Ten:

1. vezme `articles.jsonl`
2. dočasně namapuje `body_text_processed` zpět na analyzované `body_text`
3. pustí obecný analyzátor
4. odstraní reporty, které pro processed dataset už nedávají smysl

Zachované analýzy:

- `summary.json`
- `body_char_length_bins.csv`
- `body_word_length_bins.csv`
- `histogram_body_char_length.png`
- `histogram_body_word_length.png`
- `publication_year_counts.csv`
- `publication_year_counts.png`

Z analýzy se schválně mažou reporty jako:

- `type_counts_top_20.csv`
- `section_counts_top_20.csv`
- `pillar_counts_top_20.csv`
- `byline_counts_top_20.csv`
- `publication_month_counts.csv`
- `publication_weekday_counts.csv`
- `publication_hour_counts.csv`

Důvod:

- po processingu už dataset není určený na kategorizaci podle těchto metadat
- důležitější je délka textu a časové pokrytí

## Počítání velmi krátkých článků

Počet krátkých článků řeší:

- `onlyOne/processedarticles/count_short_articles.py`

Default:

- hledá články s méně než `50` slovy v `body_text_processed`

## Export krátkých článků pro ruční revizi

Pro ruční kontrolu krátkých článků existuje export:

- `short_articles_review/export_short_articles.py`

Ten:

1. čte původní raw Guardian JSONL
2. aplikuje stejný typový filtr a stejný stop-word removal
3. vybírá články pod zadaný práh slov
4. ukládá je do samostatné root složky `short_articles_review`

Výstupy tohoto exportu:

- `articles_under_50_words.jsonl`
- `articles_under_50_words.csv`
- `articles_under_50_words_readable.txt`
- `articles_under_50_words_summary.json`

Tyto exporty jsou určené k ručnímu posouzení, jestli mají krátké články ještě nějakou přidanou hodnotu.

## Typický příkaz

Processing:

```powershell
.venv\Scripts\python.exe onlyOne\processedarticles\process_articles.py
```

Analýza:

```powershell
.venv\Scripts\python.exe onlyOne\processedarticles\analyze_processed_articles.py
```

Počet článků pod 50 slov:

```powershell
.venv\Scripts\python.exe onlyOne\processedarticles\count_short_articles.py
```

Export krátkých článků:

```powershell
.venv\Scripts\python.exe short_articles_review\export_short_articles.py
```

## Smysl processed vrstvy

Tato vrstva existuje proto, aby z původního Guardian datasetu vznikl kompaktnější textový dataset pro další modelování:

- bez multimediálních a nečlánkových typů
- bez duplicit podle URL
- bez části metadat
- s očištěným textem
- s jednodušší a stabilnější strukturou pro další NLP a kombinaci s časovou řadou
