# Cocoa scoring — výsledky běhu s llama3.3:70b

**Datum běhu:** 2026-10-14 14:53 → 2026-10-16 ~14:26 CEST (elapsed ~47,5 h)
**Autor runu:** kobzyyy@gmail.com
**Model:** `llama3.3:70b` (Q4_K_M, 70.6 B parametrů, context 65 536)
**Hardware:** NVIDIA GB10 iGPU (120 GB sdílené unified VRAM, Grace-Blackwell)
**Ollama:** v0.33.3, endpoint `http://127.0.0.1:11435`
**Vstup:** `cocoaArticles/articles.jsonl` — 4 344 Guardian článků (`q=cocoa OR cacao`, 1957-03 → 2026-10)

## 1. Shrnutí

- Oskórováno **4 236 článků** (108 bylo přeskočeno — video/liveblog typy bez body textu).
- **1 661 článků (39,2 %)** má signál (`direction≠0 OR value>0`).
- **612 článků (14,4 %)** má strong signál (`value≥2`).
- Rozklad směru vyvážený: 769 bull (+1), 3 006 neutral (0), 461 bear (-1).
- 70B opravil několik invertovaných znamének, které dělala llama3.1:8b
  (např. „cocoa prices hit 50-year peak" dával 8B jako bearish místo bullish).

## 2. Distribuce skóre

### direction_of_influence

| hodnota | počet | podíl |
| :--- | ---: | ---: |
| +1 (bull) | 769 | 18,2 % |
| 0 (neutrální) | 3 006 | 71,0 % |
| −1 (bear) | 461 | 10,9 % |

### value_of_influence

| hodnota | počet |
| :--- | ---: |
| 0 — žádný signál | 2 575 |
| 1 — slabý | 1 049 |
| 2 — střední | 481 |
| 3 — silný | 9 |
| 4 — velmi silný | 122 |

### horizon_months

| hodnota | počet |
| :--- | ---: |
| 0 — bez horizontu | 2 765 |
| 1 | 257 |
| 3 | 508 |
| 6 | 430 |
| 12 | 270 |
| 24 | 2 |

### (direction, value) top kombinace

| (direction, value) | počet |
| :--- | ---: |
| (0, 0) | 2 575 |
| (0, 1) | 431 |
| (+1, 1) | 382 |
| (+1, 2) | 278 |
| (−1, 1) | 236 |
| (−1, 2) | 203 |
| (+1, 4) | 102 |
| (−1, 4) | 20 |
| (+1, 3) | 7 |
| (−1, 3) | 2 |

## 3. Porovnání s llama3.1:8b (stejný korpus, stejný prompt)

| metrika | llama3.1:8b | llama3.3:70b |
| :--- | ---: | ---: |
| signál (direction≠0 OR value>0) | 197 (4,7 %) | **1 661 (39,2 %)** |
| strong (value≥2) | 146 (3,4 %) | **612 (14,4 %)** |
| direction = +1 | 7 | **769** |
| direction = 0 | 4 162 | 3 006 |
| direction = −1 | 67 | 461 |
| wall-clock | ~13 h (4 workers) | ~47,5 h (1 worker) |
| VRAM | ~13 GB | ~61 GB |

70B má **vyvážený** rozklad směru (769 bull / 461 bear), zatímco 8B měl silný
bear-bias (7 bull / 67 bear) a invertoval znaménka u několika klíčových titulků.

## 4. Top strong signály

### Top 10 bull (direction=+1, value≥3)

| datum | d/v/h | headline |
| :--- | :--- | :--- |
| 2026-07-12 | +1/4/12m | 'Super' El Niño could cause global food price shock lasting into 2028 |
| 2026-04-03 | +1/4/6m | Friday briefing: Why does your Easter egg feel smaller? Because it is |
| 2025-12-18 | +1/4/6m | A Chocolate Orange has doubled in price – and got smaller. Why? |
| 2025-08-26 | +1/4/12m | How 'climateflation' is pushing food prices ever higher |
| 2025-07-20 | +1/4/6m | Rising food prices driven by climate crisis threaten world's poorest |
| 2025-05-21 | +1/4/12m | EU's 'chocolate crisis' worsened by climate breakdown |
| 2025-04-19 | +1/4/6m | US chocolate prices surge amid soaring cocoa costs and tariffs |
| 2025-04-04 | +1/4/3m | Cost of Easter rises as UK chocolate, lamb and hot cross bun prices soar |
| 2025-02-15 | +1/4/12m | Extreme weather expected to cause food price volatility in 2025 |
| 2024-11-13 | +1/4/6m | Soaring grocery prices helped Trump to victory |

### Top 10 bear (direction=-1, value≥3)

| datum | d/v/h | headline |
| :--- | :--- | :--- |
| 2026-03-11 | −1/4/6m | Candy makers are phasing out real cocoa in chocolate |
| 2025-10-25 | −1/4/6m | 'If you use chocolate, you're in crisis': ingredients used to beat costs |
| 2019-07-23 | −1/4/12m | Is fair trade finished? |
| 2014-10-10 | −1/4/6m | Ebola isn't just a health crisis – it's a social and economic one too |
| 2013-01-05 | −1/4/24m | What's for dinner in 2035? |
| 2011-11-30 | −1/4/3m | Fear of global slump leads to investor retreat from commodities |
| 2011-06-07 | −1/4/6m | Bankers and politicians have turned food into a betting game |
| 2011-05-05 | −1/4/3m | Oil plunge hints at end of commodities boom |
| 2011-04-08 | −1/4/3m | Ivory Coast: 100 more bodies found as ethnic tensions rise |
| 2011-04-07 | −1/4/3m | Ivory Coast crisis: Q&A |

## 5. Signál v čase (2015–2026)

| rok | total | signál | strong | signál % |
| :--- | ---: | ---: | ---: | ---: |
| 2015 | 236 | 110 | 28 | 46,6 % |
| 2016 | 170 | 61 | 21 | 35,9 % |
| 2017 | 131 | 64 | 24 | 48,9 % |
| 2018 | 124 | 47 | 13 | 37,9 % |
| 2019 | 148 | 47 | 14 | 31,8 % |
| 2020 | 146 | 43 | 12 | 29,5 % |
| 2021 | 147 | 50 | 16 | 34,0 % |
| 2022 | 134 | 42 | 14 | 31,3 % |
| 2023 | 162 | 61 | 20 | 37,7 % |
| 2024 | 175 | 77 | 41 | 44,0 % |
| 2025 | 178 | 107 | 47 | **60,1 %** |
| 2026 (do 10/14) | 125 | 47 | 11 | 37,6 % |

Pozorování: hustota signálu silně roste v letech 2024–2025 (reálně probíhající
cocoa krize — rekordní ceny, El Niño, chorobě podlehlé úrody v západní Africe).
2025 je zatím rok s nejhustším signálem (60,1 %).

## 6. Technické detaily

- **Smoke test**: před spuštěním ověřeno přes `/v1/chat/completions`.
  „Ivory Coast bans cocoa exports after disputed election" → `direction=+1, value=4, horizon=1`.
  Stejný headline 8B vyhodnotil obráceně.
- **Warm inference**: ~9 s / request (krátký prompt). Reálná rychlost na článcích
  s plným body textem: ~42 s / článek (prompt ~2 000 tokenů).
- **Infrastruktura**:
  - User-level Ollama server adoptovaný systemd-user (`loginctl enable-linger`),
    port 11435, běží i přes SSH logout.
  - 1 worker (ne 4) — 70B při ctx=65536 drží 61,5 GB VRAM, čtyři instance by se
    nevešly.
  - Full-corpus 8B workery (155k článků, 86 % hotovo) byly po dobu běhu 70B
    pozastaveny SIGTERM-em (`OLLAMA_MAX_LOADED_MODELS` default = 1).
- **Výstupy v `cocoaArticles/scoring/`**:
  - `article_cocoa_direction_value_horizon_scores.jsonl` — 4 236 záznamů
  - `articles_with_signal.tsv` — 1 661 článků, sorted dle síly (`|direction| + value`)
  - `articles_with_signal_value_ge2.tsv` — 612 silných signálů
  - `w0/` — raw per-worker výstupy
  - `logs/worker_70b.out` — log běhu
- **Starý 8B běh** je archivován v `cocoaArticles/scoring_llama31_8b/`.

## 7. Poznámky k interpretaci

- `parse_failures` metrika v logu je **misnomer**. Díky Ollama `format` schématu
  je JSON vždy validní; counter počítá případy, kdy i force-non-neutral retry
  vrátil `(0,0,0)`.
- `horizon_months = 0` při nenulovém směru/hodnotě znamená „efekt už je
  v současných cenách / krátký-krátký horizont".
- Dvě bear-top headlines z 2025–2026 („phasing out real cocoa", „if you use
  chocolate, you're in crisis") jsou kompozitně validní bear signály — výrobci
  nahrazují kakao jinými surovinami kvůli vysokým cenám, což tlačí poptávku
  po kakau dolů v dlouhém horizontu, i když ceny krátkodobě rostou.
