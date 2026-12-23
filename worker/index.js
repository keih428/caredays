// Cloudflare Worker:Stripe Checkout のセッションを作るだけ。テストモードの鍵(sk_test_…)以外は受け付けない。
// 環境変数 STRIPE_SECRET_KEY(wrangler secret で登録)、ALLOWED_ORIGIN(CORS 用、例 https://keih428.github.io)、SITE_URL(戻り先、例 https://keih428.github.io/caredays)
export default {
  async fetch(req, env) {
    const cors = { 'Access-Control-Allow-Origin': env.ALLOWED_ORIGIN, 'Access-Control-Allow-Methods': 'POST', 'Access-Control-Allow-Headers': 'Content-Type' };
    if (req.method === 'OPTIONS') return new Response(null, { headers: cors });
    if (req.method !== 'POST') return new Response('Use POST', { status: 405, headers: cors });
    if (!String(env.STRIPE_SECRET_KEY).startsWith('sk_test_')) return new Response('Test mode only', { status: 500, headers: cors });
    const { rescuer, kind, days, amount_rm } = await req.json();
    const sen = Math.round(Number(amount_rm) * 100);
    if (!Number.isFinite(sen) || sen < 2000 || sen > 500000) return new Response('Amount must be between RM 20 and RM 5,000', { status: 400, headers: cors });
    const label = kind === 'vet' ? `Vet work for ${rescuer}` : `${days} care days for ${rescuer}`;
    const body = new URLSearchParams({
      mode: 'payment',
      'line_items[0][price_data][currency]': 'myr',
      'line_items[0][price_data][product_data][name]': label,
      'line_items[0][price_data][unit_amount]': String(sen),
      'line_items[0][quantity]': '1',
      'payment_method_types[0]': 'card',  // FPX はマレーシアの Stripe アカウントが要る
      'metadata[rescuer]': rescuer, 'metadata[kind]': kind, 'metadata[days]': String(days ?? 0),
      success_url: `${env.SITE_URL}/#support/paid`,
      cancel_url: `${env.SITE_URL}/#support`,
    });
    const r = await fetch('https://api.stripe.com/v1/checkout/sessions', { method: 'POST', headers: { Authorization: `Bearer ${env.STRIPE_SECRET_KEY}`, 'Content-Type': 'application/x-www-form-urlencoded' }, body });
    const j = await r.json();
    if (!r.ok) return new Response(j.error?.message ?? 'Stripe error', { status: 502, headers: cors });
    return Response.json({ url: j.url }, { headers: cors });
  },
};
