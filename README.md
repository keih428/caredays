# CareDays

Fundraising goals that match what an animal rescue will actually spend.

CareDays forecasts how many **care days** (food, shelter and daily care for one animal) a rescuer's animals will need over the next 30 days, with a range that has been checked to hold. Supporters fund care days instead of guesses, and rescuers compare what they spent with what the model expected.

Built for the [PetFinder.my AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) hackathon.

## What is in this repository

| Path | What it does |
|---|---|
| `src/features.py` | Listing, text and photo-metadata features from the PetFinder.my Adoption Prediction data |
| `src/img_lite.py` | Photo numbers the browser can compute the same way (size, brightness, saturation, dominant colour, edges) |
| `src/evalcv.py` | Compares feature sets with 5-fold cross-validation that holds out whole rescuers, three repeats |
| `src/budget.py` | Simulates each rescuer's 30-day care days and checks whether the 80% range holds |
| `src/report.py` | Validates the model used in the demo and writes `web/metrics.json` |
| `src/export_web.py` | Exports the LightGBM model as compact JSON and builds the demo data |
| `web/` | The demo: a static site; the model runs in the browser |
| `notebooks/` | The public Kaggle notebook, end to end |

## Run it

```sh
uv venv .venv && uv pip install --python .venv/bin/python pandas numpy scikit-learn lightgbm pillow
# put the competition data in data/ (kaggle competitions download petfinder-ai-fur-good)
.venv/bin/python src/features.py && .venv/bin/python src/img_lite.py
.venv/bin/python src/export_web.py && .venv/bin/python src/report.py
python3 -m http.server 8765 --directory web
```

## How the forecast works

1. A LightGBM classifier predicts the probability that an animal is adopted the same day, within 1-7, 8-30 or 31-90 days, or not within 100 days.
2. These become a survival curve; for an animal already listed for *s* days we sample the remaining days in care.
3. Summing over a rescuer's animals gives the 30-day care days. A shared factor per rescuer widens the range, because animals of the same rescuer are adopted faster or slower together.
4. Care days times a daily cost, plus outstanding vet work, gives the budget.

## Data and licences

The model is trained on the PetFinder.my Adoption Prediction dataset, used under the competition rules. Animals shown in the demo come from that dataset; rescuer names and listing dates are invented. Payments run in test mode. Code is MIT licensed.
