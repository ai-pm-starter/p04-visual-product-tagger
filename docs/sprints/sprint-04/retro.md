# Sprint 4 retro

Nov 28, 2026 · PM: Prashant

## Keep
- **Compute the expensive part once.** CLIP embeddings for 44k photos took 14 minutes, then zero-shot, the trained layer, the review rule and the app all reused them in seconds.
- **Same test set, same scoring for every approach** (`evals/metrics.py`), plus balanced accuracy and a majority baseline, which exposed that zero-shot did worse than guessing on usage and season.
- **Measure, don't guess:** Gemini's real token cost (1,064 per tiny photo, 4× my estimate) came from Google's token counter, not an assumption.
- **Test the app against the eval:** the app's tags match the offline eval on every sample, so the demo shows the same model the numbers describe.
- **PM decisions on targets up front:** category, colour families and season were decided on the data before any model ran.

## Stop
- **Assuming free tiers stay free.** Hugging Face moved app Spaces behind PRO; an org needed a Team plan. Check hosting terms before building the deploy path.
- **Running the eval's API calls on a day other projects already used the quota.** Gemini 3.6 Flash was exhausted by P3, so only the lighter model ran.
- **Writing data-card claims without looking at enough images** ("no models in photos" was wrong for some clothing).

## Try
- **Full-size photos** (the 25 GB dataset) to see whether the bars are met without review.
- **A Gemini budget per day across projects**, and run API evals first thing after the quota resets.
- **Plan hosting memory early:** loading only CLIP's image half cut memory to ~670 MB; consider ONNX for even smaller hosts.
