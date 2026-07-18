import fs from "node:fs";
import path from "node:path";

type OddsPayload = {
  FixtureId: number;
  MessageId: string;
  Ts: number;
  Bookmaker: string;
  BookmakerId: number;
  SuperOddsType: string;
  GameState: unknown;
  InRunning: boolean;
  MarketParameters: string | null;
  MarketPeriod: string | null;
  PriceNames: string[];
  Prices: number[];
  Pct: string[];
};

type NormalizedMarket = {
  fixtureId: number;
  marketKey: string;
  timestamp: number;
  inRunning: boolean;
  marketType: string;
  marketParameters: string | null;
  marketPeriod: string | null;
  outcomes: Array<{
    name: string;
    decimalOdds: number;
    probability: number;
  }>;
};

function makeMarketKey(payload: OddsPayload): string {
  return [
    payload.FixtureId,
    payload.SuperOddsType,
    payload.MarketParameters ?? "none",
    payload.MarketPeriod ?? "full_match",
  ].join("|");
}

function normalizeOdds(payload: OddsPayload): NormalizedMarket {
  return {
    fixtureId: payload.FixtureId,
    marketKey: makeMarketKey(payload),
    timestamp: payload.Ts,
    inRunning: payload.InRunning,
    marketType: payload.SuperOddsType,
    marketParameters: payload.MarketParameters,
    marketPeriod: payload.MarketPeriod,
    outcomes: payload.PriceNames.map((name, index) => ({
      name,
      decimalOdds: payload.Prices[index] / 1000,
      probability: Number(payload.Pct[index]) / 100,
    })),
  };
}

function readJsonl(filename: string): OddsPayload[] {
  const content = fs.readFileSync(filename, "utf8");

  return content
    .split("\n")
    .filter(Boolean)
    .map((line) => JSON.parse(line) as OddsPayload);
}

function main(): void {
  const dataDirectory = path.resolve(process.cwd(), "data");

  const oddsFiles = fs
    .readdirSync(dataDirectory)
    .filter((filename) => filename.startsWith("odds-") && filename.endsWith(".jsonl"));

  const latestMarkets = new Map<string, NormalizedMarket>();

  for (const filename of oddsFiles) {
    const records = readJsonl(path.join(dataDirectory, filename));

    for (const record of records) {
      const normalized = normalizeOdds(record);
      const existing = latestMarkets.get(normalized.marketKey);

      if (!existing || normalized.timestamp >= existing.timestamp) {
        latestMarkets.set(normalized.marketKey, normalized);
      }
    }
  }

  const output = Array.from(latestMarkets.values()).sort(
    (a, b) => b.timestamp - a.timestamp,
  );

  const outputPath = path.join(dataDirectory, "latest-markets.json");
  fs.writeFileSync(outputPath, JSON.stringify(output, null, 2));

  console.log(`Normalized ${output.length} live markets`);
  console.log(`Saved to ${outputPath}`);

  console.log(
    output
      .slice(0, 10)
      .map((market) => ({
        fixtureId: market.fixtureId,
        market: market.marketType,
        parameters: market.marketParameters,
        period: market.marketPeriod,
        outcomes: market.outcomes,
      })),
  );
}

main();
