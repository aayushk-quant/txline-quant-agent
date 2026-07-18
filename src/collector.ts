import fs from "node:fs";
import path from "node:path";
import { EventSource } from "eventsource";

import * as anchor from "@coral-xyz/anchor";
import { Program } from "@coral-xyz/anchor";
import { PublicKey } from "@solana/web3.js";

import * as users from "../../tx-on-chain/examples/devnet/common/users";
import * as config from "../../tx-on-chain/examples/devnet/common/config";
import { Txoracle } from "../../tx-on-chain/examples/devnet/types/txoracle";
import TxoracleJson from "../../tx-on-chain/examples/devnet/idl/txoracle.json";

type StreamKind = "odds" | "scores";

type UnknownPayload = {
  FixtureId?: number;
  fixtureId?: number;
  Ts?: number;
  ts?: number;
  [key: string]: unknown;
};

const dataDirectory = path.resolve(process.cwd(), "data");
fs.mkdirSync(dataDirectory, { recursive: true });

function fixtureIdFromPayload(payload: UnknownPayload): string {
  const fixtureId = payload.FixtureId ?? payload.fixtureId;
  return fixtureId === undefined ? "unknown" : String(fixtureId);
}

function savePayload(kind: StreamKind, payload: UnknownPayload): void {
  const fixtureId = fixtureIdFromPayload(payload);
  const filename = path.join(dataDirectory, `${kind}-${fixtureId}.jsonl`);

  const record = {
    receivedAt: Date.now(),
    kind,
    ...payload,
  };

  fs.appendFileSync(filename, `${JSON.stringify(record)}\n`, "utf8");
}

function startStream(kind: StreamKind): void {
  let lastSeenId: string | undefined;

  const connect = (): void => {
    const streamUrl = `${config.API_BASE_URL}/${kind}/stream`;

    console.log(`[${kind}] Connecting to ${streamUrl}`);

    const eventSource = new EventSource(streamUrl, {
      fetch: async (input, init) => {
        const headers: Record<string, string> = {
          ...(init?.headers as Record<string, string>),
          Authorization: `Bearer ${users.authState.jwt}`,
          "X-Api-Token": users.authState.apiToken,
          Accept: "text/event-stream",
          "Cache-Control": "no-cache",
        };

        if (lastSeenId) {
          headers["Last-Event-ID"] = lastSeenId;
        }

        let response = await fetch(input, {
          ...init,
          headers,
        });

        if (response.status === 401 || response.status === 403) {
          console.log(`[${kind}] Renewing guest JWT`);
          const renewedJwt = await users.renewJwt();

          response = await fetch(input, {
            ...init,
            headers: {
              ...headers,
              Authorization: `Bearer ${renewedJwt}`,
            },
          });
        }

        return response;
      },
    });

    eventSource.onopen = () => {
      console.log(`[${kind}] Stream opened`);
    };

    eventSource.onmessage = (event) => {
      if (event.lastEventId) {
        lastSeenId = event.lastEventId;
      }

      try {
        const payload = JSON.parse(event.data) as UnknownPayload;
        savePayload(kind, payload);

        console.log(
          `[${kind}] fixture=${fixtureIdFromPayload(payload)} ts=${payload.Ts ?? payload.ts ?? "unknown"}`,
        );
      } catch (error) {
        console.error(`[${kind}] Invalid JSON payload`, error);
      }
    };

    eventSource.onerror = (error) => {
      console.error(`[${kind}] Stream error`, error);
    };
  };

  connect();
}

async function main(): Promise<void> {
  const provider = anchor.AnchorProvider.env();
  anchor.setProvider(provider);

  const program = new Program<Txoracle>(
    TxoracleJson as unknown as Txoracle,
    provider,
  );

  const mintAddress = process.env.TOKEN_MINT_ADDRESS;
  const walletPath = process.env.ANCHOR_WALLET;

  if (!mintAddress) {
    throw new Error("TOKEN_MINT_ADDRESS is not set");
  }

  if (!walletPath) {
    throw new Error("ANCHOR_WALLET is not set");
  }

  const tokenMint = new PublicKey(mintAddress);

  await users.setupUser(
    "Quant Agent",
    walletPath,
    tokenMint,
    provider.connection,
    program,
    1,
    4,
    [],
    undefined,
    undefined,
  );

  console.log("Authentication complete");

  startStream("odds");
  startStream("scores");
}

main().catch((error) => {
  console.error("Collector failed:", error);
  process.exit(1);
});
