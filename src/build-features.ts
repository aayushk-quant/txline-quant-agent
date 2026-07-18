import fs from "node:fs";
import path from "node:path";

type RawOdds = {
  FixtureId: number;
  Ts: number;
  SuperOddsType: string;
  InRunning: boolean;
  MarketParameters: string | null;
  MarketPeriod: string | null;
  PriceNames: string[];
  Prices: number[];
  Pct: string[];
};

type FeatureRow = {
  fixtureId: number;
  timestamp: number;
  marketKey: string;
  marketType: string;
  line: number | null;
  period: string;
  inRunning: boolean;
  outcomeA: string | null;
  outcomeB: string | null;
  probabilityA: number | null;
  probabilityB: number | null;
  decimalOddsA: number | null;
  decimalOddsB: number | null;
  secondsSincePreviousUpdate: number | null;
  probabilityAChange: number | null;
  probabilityBChange: number | null;
  decimalOddsAChange: number | null;
  decimalOddsBChange: number | null;
};

function parseLine(parameters: string | null): number | null {
  if (!parameters) return null;

  const match = parameters.match(/(?:^|;)line=(-?\d+(?:\.\d+)?)/);
  return match ? Number(match[1]) : null;
}

function finiteNumber(value: unknown, scale = 1): number | null {
  const parsed = Number(value);

  if (!Number.isFinite(parsed)) {
    return null;
  }

  return parsed / scale;
}

function makeMarketKey(record: RawOdds): string {
  return [
    record.FixtureId,
    record.SuperOddsType,
    record.MarketParameters ?? "none",
    record.MarketPeriod ?? "full_match",
  ].join("|");
}

function readAllOddsRecords(dataDirectory: string): RawOdds[] {
  const filenames = fs
    .readdirSync(dataDirectory)
    .filter(
      (filename) =>
        filename.startsWith("odds-") && filename.endsWith(".jsonl"),
    );

  const records: RawOdds[] = [];

  for (const filename of filenames) {
    const content = fs.readFileSync(
      path.join(dataDirectory, filename),
      "utf8",
    );

    for (const line of content.split("\n")) {
      if (!line.trim()) continue;
      records.push(JSON.parse(line) as RawOdds);
    }
  }

  return records.sort((a, b) => a.Ts - b.Ts);
}

function csvEscape(value: unknown): string {
  if (value === null || value === undefined) return "";

  const text = String(value);

  if (text.includes(",") || text.includes('"') || text.includes("\n")) {
    return `"${text.replaceAll('"', '""')}"`;
  }

  return text;
}

function main(): void {
  const dataDirectory = path.resolve(process.cwd(), "data");
  const records = readAllOddsRecords(dataDirectory);

  const previousByMarket = new Map<string, FeatureRow>();
  const rows: FeatureRow[] = [];

  for (const record of records) {
    const key = makeMarketKey(record);
    const previous = previousByMarket.get(key);

    let probabilityA = finiteNumber(record.Pct[0], 100);
    let probabilityB = finiteNumber(record.Pct[1], 100);

    const decimalOddsA = finiteNumber(record.Prices[0], 1000);
    const decimalOddsB = finiteNumber(record.Prices[1], 1000);

    // Derive de-vigged probabilities from decimal odds when Pct is absent.
    if (
      (probabilityA === null || probabilityB === null) &&
      decimalOddsA !== null &&
      decimalOddsB !== null &&
      decimalOddsA > 1 &&
      decimalOddsB > 1
    ) {
      const impliedA = 1 / decimalOddsA;
      const impliedB = 1 / decimalOddsB;
      const total = impliedA + impliedB;

      probabilityA = impliedA / total;
      probabilityB = impliedB / total;
    }

    // Ignore empty/reset messages with no usable market values.
    if (
      probabilityA === null &&
      probabilityB === null &&
      decimalOddsA === null &&
      decimalOddsB === null
    ) {
      continue;
    }

    const row: FeatureRow = {
      fixtureId: record.FixtureId,
      timestamp: record.Ts,
      marketKey: key,
      marketType: record.SuperOddsType,
      line: parseLine(record.MarketParameters),
      period: record.MarketPeriod ?? "full_match",
      inRunning: record.InRunning,

      outcomeA: record.PriceNames[0] ?? null,
      outcomeB: record.PriceNames[1] ?? null,

      probabilityA,
      probabilityB,

      decimalOddsA,
      decimalOddsB,

      secondsSincePreviousUpdate: previous
        ? (record.Ts - previous.timestamp) / 1000
        : null,

      probabilityAChange:
        previous?.probabilityA != null && probabilityA != null
          ? probabilityA - previous.probabilityA
          : null,

      probabilityBChange:
        previous?.probabilityB != null && probabilityB != null
          ? probabilityB - previous.probabilityB
          : null,

      decimalOddsAChange:
        previous?.decimalOddsA != null && decimalOddsA != null
          ? decimalOddsA - previous.decimalOddsA
          : null,

      decimalOddsBChange:
        previous?.decimalOddsB != null && decimalOddsB != null
          ? decimalOddsB - previous.decimalOddsB
          : null,
    };

    rows.push(row);
    previousByMarket.set(key, row);
  }

  const headers = Object.keys(rows[0] ?? {});

  const csv = [
    headers.join(","),
    ...rows.map((row) =>
      headers
        .map((header) => csvEscape(row[header as keyof FeatureRow]))
        .join(","),
    ),
  ].join("\n");

  fs.writeFileSync(
    path.join(dataDirectory, "features.json"),
    JSON.stringify(rows, null, 2),
  );

  fs.writeFileSync(
    path.join(dataDirectory, "features.csv"),
    csv,
  );

  console.log(`Built ${rows.length} feature rows`);
  console.log(`Markets tracked: ${previousByMarket.size}`);
}

main();
