# Putting TrustFed on the internet (HTTPS)

Status, stated plainly: the files below were written and syntax-checked but **not deployed or load-tested by the author**
(the build environment had no Docker daemon and no cloud account). Treat the first deployment as something you verify yourself.

## Option A: quick demo link (no server, nothing to rent)
Good for showing the phone app from another network for an hour.

1. Start TrustFed on your laptop: `python -m trustfed --port 8090 --db demo.db` (with `TRUSTFED_ADMIN_KEY` set).
2. Install a tunnel tool such as Cloudflare's `cloudflared`, then run `cloudflared tunnel --url http://localhost:8090`.
   It prints a temporary `https://...` address that forwards to your laptop. (Check the tool's own documentation; not tested here.)
3. In the console, put that `https://...` address in "Address the phones use" and create the phone experiment. Phones on any network can join.
4. When you stop the tunnel, the link stops working. Anyone who has the link can reach the login page, so use a long admin key.

## Option B: a small server with a real domain and automatic HTTPS
Needs: a small Linux server (any provider; 1 GB RAM is enough for the demo), Docker with the compose plugin, and a domain name
(a free subdomain from a dynamic-DNS service works) pointing to the server's IP address.

1. Copy the project to the server (`git clone` or upload the zip).
2. `cp .env.example .env` and set `TRUSTFED_ADMIN_KEY` (long random value) and `DOMAIN`.
3. Open only ports 80 and 443 in the provider's firewall.
4. `docker compose -f deploy/docker-compose.prod.yml --env-file .env up -d --build`
5. Open `https://YOUR_DOMAIN`, paste the admin key, check `https://YOUR_DOMAIN/healthz`.
6. Back up the database: it lives in the `trustfed-data` Docker volume (`/data/trustfed.db`).

What this gives you: TLS certificate from Let's Encrypt (renewed automatically by Caddy), the app reachable only through the proxy,
the `Strict-Transport-Security` header, and a Content-Security-Policy.

## Checklist for the cloud demo (feature 6)
- **Secure API keys**: set a long random `TRUSTFED_ADMIN_KEY` (for example `python -c "import secrets; print(secrets.token_urlsafe(32))"`) in `.env`, never commit `.env`, hand each client only its own key. Keys are stored only as SHA-256 hashes.
- **HTTPS and domain**: Option B (Caddy gets the certificate by itself). Set `TRUSTFED_HTTPS=1` and `TRUSTFED_BEHIND_PROXY=1` (already set in `deploy/docker-compose.prod.yml`).
- **Database**: SQLite on a Docker volume on the server (survives restarts). A separate cloud database such as PostgreSQL is NOT implemented.
- **Remote device test**: open `https://your-domain/client#exp=..&key=..` on a phone over mobile data (not the same Wi-Fi) and check it connects; this was not done by the author.

## What is still not production grade
- One server process with SQLite: no high availability, no horizontal scaling. Fine for a demo with tens of clients, untested beyond that.
- No load test, no monitoring beyond `/healthz` and `/metrics`, no automated backups, no key rotation, no secure aggregation.
- Phone clients still train on a demo dataset that the server hands out. Real private data on devices would need a native app.
- Plain HTTP on a Wi-Fi network (the laptop demo) is fine for a classroom, never for real data.
