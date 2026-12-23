# Checkout worker (Stripe test mode)

Creates a Stripe Checkout session for a care-day or vet-work payment. Refuses anything but a test key, and amounts outside RM 20 – RM 5,000.

```sh
npx wrangler secret put STRIPE_SECRET_KEY   # paste a sk_test_ key
npx wrangler deploy
```

Then set `checkoutUrl` in `web/data.json` (`cfg.checkout_url`) to the worker URL. Without it, the demo uses its built-in test dialog.
