// Freezes a set of hourly bars into fixtures/, so the statistics are reproducible and the
// test suite never depends on an exchange being reachable — or on the market being the
// same shape it was the day the numbers in the README were written.
import {writeFileSync, mkdirSync} from "node:fs";

const SYMBOLS = ["ETHUSDT", "BTCUSDT", "BNBUSDT", "SOLUSDT", "LTCUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT"];
const LIMIT = 1000;

const series = {};
for (const symbol of SYMBOLS) {
  const url = `https://api.binance.com/api/v3/klines?symbol=${symbol}&interval=1h&limit=${LIMIT}`;
  const rows = await fetch(url).then(r => r.json());
  series[symbol] = rows.map(row => ({t: row[0], c: Number(row[4])}));
  console.log(`${symbol}: ${rows.length} bars`);
}

mkdirSync("fixtures", {recursive: true});
writeFileSync("fixtures/hourly.json", JSON.stringify({capturedAt: Date.now(), interval: "1h", series}));
