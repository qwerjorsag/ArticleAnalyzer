# allArticlesDirectionValueHorizon

Samostatný skript pro scoring celé časové řady Guardian článků na tři metriky:

- `direction_of_influence` v rozsahu `-1, 0, 1`
- `value_of_influence` v rozsahu `0..5`
- `horizon_months` v rozsahu `0..24`

Všechny výstupy se ukládají přímo do:

`allArticlesDirectionValueHorizon/`

Hlavní soubory:

- `article_direction_value_horizon_scores.jsonl`
- `article_direction_value_horizon_summary.json`
- `article_direction_value_horizon.log`

Spuštění:

```powershell
ollama serve
.venv\Scripts\python.exe allArticlesDirectionValueHorizon\run_all_articles_direction_value_horizon.py --resume
```

Použitý default model je `llama3.1:8b`.

Poznámky:

- Skript skóruje celý vstupní `onlyOne/articles/articles.jsonl`.
- Resume režim přeskočí už nascórované `article_key`.
- Pokud máš i záznamy typu `video`, `liveblog`, `gallery`, můžeš je zahrnout přepínačem `--allow-excluded-types`.
