# CareDays: fundraising goals that match what a rescue will actually spend

## The problem

A rescuer in Selangor with twenty cats has to answer one question every month: how much money will I need? Today the answer is a guess, and supporters cannot tell whether a goal of RM 3,000 is honest, padded or far too low. The money a rescue really spends goes on the days each animal waits for a home: food, shelter, daily care, and the vet work that has to happen before adoption. If we can forecast those days, we can forecast the money, and we can show supporters why.

## What we built

CareDays turns a rescuer's listings into a monthly care budget with an honest range.

- **For rescuers**, a page shows how many care days their animals are expected to need over the next 30 days, as a grid where each column is a day and each square an animal still in care. Each animal gets its chance of a home within 30 days and its expected care days. Vet work still outstanding (vaccination, deworming, sterilisation) is listed and priced separately. At the end of the month the rescuer enters what they spent; daily care is compared with the forecast range and vet bills with the outstanding vet work.
- **For supporters**, each rescuer has a goal measured in care days. One care day is food, shelter and care for one animal for one day, about RM 6 for a cat and RM 9 for a dog. Supporters cover 5 or 30 days, or pay toward vet work. Covered days fill the rescuer's grid.
- **New listings** get a forecast as they are typed, including simple numbers read from the main photo. The model runs in the browser; nothing is sent to a server.

## Who pays and how the money flows

Supporters pay into a rescuer's care fund or vet fund through Stripe Checkout (Stripe Connect would pay rescuers directly). Each payment is labelled as care days or vet work, and the monthly spending check shows supporters whether the money matched the need. In the demo, payments run in Stripe test mode and no card is asked for; rescuer names and listing dates are invented; animals come from the PetFinder.my Adoption Prediction dataset.

## Data science

**Data.** 14,993 PetFinder.my listings from 5,595 rescuers. Adoption speed is recorded in five intervals: same day, 1-7, 8-30 and 31-90 days, or not adopted within 100 days (28% of listings). We treat this as time-to-event data censored at 100 days.

**Model.** A LightGBM classifier predicts the probability of each interval from what a rescuer types into a listing, eight numbers computed from the main photo, and the rescuer's track record. The probabilities become a survival curve (uniform within an interval, the 31-90 day hazard carried past day 90). For an animal already listed for *s* days we sample the remaining days, sum over the rescuer's animals and cap at the 30-day horizon.

**Validation on rescuers the model has never seen.** The same rescuer writes similar listings and rehomes through the same network, so a random split leaks. With a random split the model without track record scores a quadratic kappa of 0.409; holding out whole rescuers drops it to 0.384. Every number we report uses held-out rescuers (5 folds by rescuer, three repeats).

**Calibration.** Split into ten groups by predicted care days in the first 100 days, the average prediction and the observed value agree within about one day in every group (for example 45.4 predicted, 45.4 observed). The forecast for animals already listed is calibrated too: for animals still in care after 10, 30 and 60 days, the predicted and observed care days over the next 30 days average 23.5 vs 23.6, 26.8 vs 26.8 and 25.9 vs 25.9.

**An honest range.** Summing each animal independently gave an 80% range for a rescuer's 30-day total that held only 72% of the time: animals of the same rescuer are adopted faster or slower together. We add one shared multiplicative factor per rescuer, tune its size on half of the 507 rescuers with five or more listings and test on the other half. The range then held 78% and 82% of the time, with a width of about 60% of the forecast.

**The track record matters more than any animal feature.** Better per-animal models barely moved the error in a rescuer's monthly total: adding text, Google Vision labels and listing counts improved log loss from 1.391 to 1.370 while the typical error in the rescuer total stayed at 18-19%. What moved it was how fast the rescuer's other animals found homes. With that track record the median error in a rescuer's 30-day total fell from 18.4% to 13.3% (a flat average for every animal: 21.4%), and log loss from 1.359 to 1.286. Littermates listed together are excluded from the track record because their outcomes are not independent. First-time rescuers get the model without a track record and a larger shared factor; their 80% range held 78% and 83% of the time on held-out rescuers, at about 76% of the forecast wide instead of 60%.

**What we tried and dropped.** Description text (length, sentiment, TF-IDF) did not help. Google Vision labels helped but are not available for a new listing, so we replaced them with photo numbers the browser computes identically to our Python code (size, brightness, saturation, dominant colour, edge strength), which recovered most of the gain.

**What the data cannot support.** Within the same rescuer and species, adjusting for age, vaccinated animals waited longer (+0.25 intervals), sterilised animals longer (+0.45) and animals with three or more photos longer (+0.13). Animals that wait long get vaccinated and photographed while they wait, so these fields record history, not causes. We therefore never tell supporters that funding a vaccine gets an animal adopted faster; vet work is budgeted because it must be paid for.

## Impact and feasibility

The forecast gives every rescuer a goal with a reason behind it: this many animals, this many days, this much food. Supporters get a concrete unit, and the monthly spending check gives them a reason to come back. The three demo rescuers need roughly RM 3,000 to RM 5,000 of daily care each over 30 days, plus outstanding vet work. A rescuer who joins with ten animals gets a wide range; as their own adoptions come in, the range tightens, which rewards rescuers for keeping listings up to date.

Abuse controls follow the same logic. Spending far outside the forecast range asks for a note and receipts. In the data, 22 to 39 listings have a description almost identical to another rescuer's listing; such listings would be held for review before receiving funds. Bot traffic on the payment flow would be filtered with rate limits and a synthetic-traffic test set.

## Cost

CareDays is a static site. The model is a 320 KB JSON file evaluated in the browser, so there is no inference server. Hosting on GitHub Pages and a Cloudflare Worker for payment sessions fit within free tiers: the running cost for 1,000 monthly users is close to zero. The main cost is payment processing: Stripe in Malaysia charges 3% + RM 1.00 for domestic cards and FPX. A minimum payment of RM 20 and monthly recurring gifts keep fees near 4-5% of what supporters give.

## Limitations

The listings come from the 2019 PetFinder.my Kaggle dataset and may not reflect today's adoption market. Waits beyond 100 days are extrapolated. The dataset has no listing dates, so the track record uses a rescuer's other listings rather than strictly earlier ones; a live system would use only past adoptions. The cost of a care day is a public average that each rescuer should replace with their own.
