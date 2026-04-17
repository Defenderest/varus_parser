# VARUS Parser Test Task

Python solution for the test assignment (integration + AI + parsing):

- reads product requests from `products.txt`
- normalizes product names via OpenAI API
- searches relevant products on `varus.ua` (OpenAI web search + fallback HTML scraping)
- calculates the minimum number of packages needed to cover requested quantity
- writes a `CSV` file in the format `Product | Item | Quantity | URL`
- saves CSV as `UTF-8 with BOM`, semicolon-delimited, quoted fields (Excel-friendly)

## Requirements

- Python 3.10+
- OpenAI API key

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

## OpenAI API Setup

1. Create an API key at https://platform.openai.com/api-keys
2. Copy `.env.example` to `.env`
3. Set `OPENAI_API_KEY`

```bash
copy .env.example .env
```

Example `.env`:

```env
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4.1-mini
OPENAI_SEARCH_MODEL=gpt-4.1-mini
LOG_LEVEL=INFO
```

## Input File Format

Each line must follow:

```text
<product name>, <quantity> <unit>
```

Supported units:

- `шт.` / `штук` (pieces)
- `гр.` / `г.` (grams)
- `кг` (kilograms)

Additional accepted units (optional):

- `л` (liters)
- `мл` (milliliters)

Supported quality prefixes:

- `малий`, `середній`, `великий` (including gender forms)

Note: parsing rules are currently tailored for Ukrainian product strings.

## Run

```bash
python -m varus_parser --input products.txt --output result.csv
```

Options:

- `--input` - input TXT path
- `--output` - output CSV path
- `--search-limit` - max candidates per product (default: 7)
- `--workers` - number of parallel workers for product processing
- `--ai-candidates` - number of top candidates sent to AI relevance step

Faster run example:

```bash
python -m varus_parser --input products.txt --output result.csv --workers 6 --ai-candidates 4
```

## Matching Algorithm

1. Parse requested quantity into a base unit:
   - kg -> grams
   - g -> grams
   - pcs -> pieces
2. Collect candidate products with the same unit and parsed package size.
3. Apply strict lexical filtering before AI scoring (reject mismatched processing variants such as smoked/marinated/grilled if not requested).
4. Run batch AI evaluation for relevance and strict match flag.
5. Compute package count:

```text
units = ceil(required / per_unit)
```

6. Choose the best candidate by:
   - higher `relevance`
   - lower excess
   - fewer packages

Example:

- requested: `цукор, 1700 гр`
- found: `Цукор білий 1 кг`
- result: `2`

## Output Format

CSV columns:

- `Продукт`
- `Товар`
- `Кількість`
- `Посилання`

If no valid item is found, the row contains `NOT FOUND: <reason>`.

## Project Structure

```text
src/varus_parser/
  config.py
  main.py
  matcher.py
  models.py
  openai_service.py
  output.py
  parser.py
  units.py
  varus_scraper.py
products.txt
example_result.csv
requirements.txt
```

## Example Files

- input example: `products.txt`
- output example: `example_result.csv`

## Notes

- If OpenAI web search is unavailable or returns no usable results, the app falls back to HTML search parsing on `varus.ua`.
- Logs include integration errors and final matching stats.
- Performance optimizations include:
  - OpenAI caching for normalization, web search, and relevance
  - batch relevance evaluation (single AI request for multiple candidates)
  - parallel processing for product list
