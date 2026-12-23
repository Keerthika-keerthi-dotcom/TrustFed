# Running TrustFed on several real devices

The phone/web client is a normal web page (`/client`), so any device with a browser on the same Wi-Fi can be a client: Android phone, iPhone, another laptop. Each device trains on its own shard inside the browser and sends only the update.
The Client status table shows a **Device** column (for example `Android CPH2481 / Chrome`, `Windows / Edge`) so you can show that the clients really are different devices.

## Steps
1. Server laptop: start the server with `--host 0.0.0.0` (as in the quick start). The first time, Windows asks to allow Python through the firewall: choose **Allow** for private networks.
2. Find the laptop's IPv4 address (`ipconfig`), for example `10.221.160.143`.
3. On every other device, open `http://<laptop IP>:8090/healthz` in the browser. It must show `ok`. If it does not, the device is not on the same Wi-Fi or the firewall is blocking it (some college Wi-Fi blocks device-to-device traffic: use a phone hotspot instead).
4. In the console, card **Phone / client app**: set Clients to the number of devices plus any bots, choose the Dataset, put `http://<laptop IP>:8090` in **Address the phones use**, press **Create phone experiment**.
5. Send each device its own join link (WhatsApp to yourself works) and press **Connect**, then **Start training** on the device.
6. Missing devices can be played by bots on any laptop: `python scripts/phone_bots.py --url http://<laptop IP>:8090 --exp <id> --keys <keys>` (needs only Python and numpy).
7. Optional: set **Min clients** (for example 4 of 6) and **Wait (s)** so the round still closes when a device goes offline (partial participation).
8. Open the experiment in the console: Client status shows each device, whether it is online, its trust and weight; Round status shows who is missing.

## Honest scope
- Tested by the author in the sandbox with an emulated phone browser plus bots, and earlier on a real OPPO phone with the laptop. Please do your own test with 2 or more real devices before the demo.
- The data shard is served by the server from a public dataset; a device does not hold its own private data. Truly private on-device data would need a native app.
- Plain HTTP is fine for a classroom Wi-Fi, not for real data (see `docs/DEPLOY.md` for HTTPS).
