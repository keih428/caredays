# CareDays: 3-minute video script

Rule of thumb: show the working product in the first 30 seconds; numbers on screen are the real ones from `web/metrics.json`.

| Time | Screen | Narration |
|---|---|---|
| 0:00-0:20 | Rescuer A's grid fills in, column by column | "A rescuer with twenty-one animals has to raise money every month without knowing how much they need. CareDays answers that: about 520 care days over the next 30 days, most likely between 390 and 690." |
| 0:20-0:45 | Table of animals; hover one range bar | "Each animal gets its chance of a home this month and its expected days in care. Vet work still to do is priced separately, because it has to be paid whether or not it speeds adoption." |
| 0:45-1:15 | Supporter page; click "Cover 30 days", test-mode dialog, confirm; back to the grid, dark squares appear | "Supporters fund care days, not guesses. One care day is food, shelter and care for one animal, about six ringgit for a cat. Payments run through Stripe; this demo uses test mode." |
| 1:15-1:40 | Add an animal: type a listing, upload a photo, forecast updates | "New listings get a forecast as they are typed. The model, including the photo, runs in the browser, so CareDays needs no server." |
| 1:40-2:30 | Method page: random vs rescuer split; calibration dots; coverage 72% → 78-82%; error 18% → 13% | "We test only on rescuers the model has never seen. Predictions match outcomes across the range. Adding up animals independently gave a range that held only 72% of the time; one shared factor per rescuer brings it to 80. And a rescuer's own track record cuts the error in their monthly total from 18 to 13 percent, so the range tightens as they use CareDays." |
| 2:30-2:45 | Method page: "What the data cannot tell you" | "Vaccinated and well-photographed animals waited longer in the data, because long waits lead to more care, not the reverse. We don't sell that as a cause." |
| 2:45-3:00 | Spending check: enter an amount, flag appears | "At month end, spending is checked against the forecast, so supporters see the money matched the need. Close to zero running cost, open source, ready for PetFinder.my." |
