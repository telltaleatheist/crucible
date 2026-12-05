/**
 * `holdModel`: a lease on a model's residency (`POST /v1/holds`) that renews itself, opens a new
 * one when the server says the old one ended, and is released on demand. Owen, 2026-12-05: "if
 * the calling program closes then it should bring the model down": a process that stops stops
 * renewing, so the server lets the hold lapse.
 *
 * Run: `npm run test:unit`.
 */

import assert from 'node:assert/strict';
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import { AddressInfo } from 'node:net';
import { after, before, test } from 'node:test';

import { CrucibleClient, CrucibleConfigError } from '../src/index.js';

const calls: { method: string; path: string; body: string }[] = [];
let renewAnswers: number[] = [];
let opened = 0;
let server: Server;
let base = '';

function json(response: ServerResponse, status: number, body: unknown): void {
  response.writeHead(status, { 'Content-Type': 'application/json' });
  response.end(JSON.stringify(body));
}

function hold(id: string): Record<string, unknown> {
  return {
    hold_id: id, model: 'qwen4-35b-a3b', client: 'unit-holds', ttl_s: 3,
    opened_at: '2026-12-05T00:00:00+00:00', expires_at: '2026-12-05T00:00:03+00:00',
  };
}

before(async () => {
  server = createServer((request: IncomingMessage, response: ServerResponse) => {
    let body = '';
    request.on('data', (chunk) => { body += chunk; });
    request.on('end', () => {
      const path = request.url ?? '';
      calls.push({ method: request.method ?? '', path, body });
      if (request.method === 'POST' && path === '/v1/holds') {
        opened += 1;
        json(response, 201, hold(`h${opened}`));
      } else if (request.method === 'POST' && path.startsWith('/v1/holds/')) {
        const status = renewAnswers.shift() ?? 200;
        if (status === 404) {
          json(response, 404, { error: { code: 'hold_not_found', message: 'it lapsed' } });
        } else {
          json(response, 200, hold(path.slice('/v1/holds/'.length)));
        }
      } else if (request.method === 'DELETE' && path.startsWith('/v1/holds/')) {
        json(response, 200, { released: hold(path.slice('/v1/holds/'.length)) });
      } else {
        json(response, 404, { error: { code: 'not_found', message: path } });
      }
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

after(() => {
  server.close();
});

function client(): CrucibleClient {
  return new CrucibleClient({ url: base, token: 'the-token', clientName: 'unit-holds' });
}

test('a hold is opened with the model and ttl, renewed, and released', async () => {
  calls.length = 0;
  renewAnswers = [];
  const handle = await client().holdModel('qwen4-35b-a3b', { ttlS: 3, renewEveryS: 0.2 });
  assert.equal(handle.model, 'qwen4-35b-a3b');
  const first = calls.find((c) => c.method === 'POST' && c.path === '/v1/holds');
  assert.ok(first);
  assert.deepEqual(JSON.parse(first.body), { model: 'qwen4-35b-a3b', ttl_s: 3 });
  await new Promise((resolve) => setTimeout(resolve, 550));
  const renewals = calls.filter((c) => c.method === 'POST' && c.path === `/v1/holds/${handle.id}`);
  assert.ok(renewals.length >= 2, `renewed ${renewals.length} times`);
  await handle.release();
  assert.ok(calls.some((c) => c.method === 'DELETE' && c.path === `/v1/holds/${handle.id}`));
  const after = calls.length;
  await new Promise((resolve) => setTimeout(resolve, 450));
  assert.equal(calls.length, after, 'nothing is renewed after release');
});

test('a hold the server ended is replaced by a new one', async () => {
  renewAnswers = [404];
  const handle = await client().holdModel('qwen4-35b-a3b', { ttlS: 3, renewEveryS: 1 });
  const before = handle.id;
  await handle.renew();
  assert.notEqual(handle.id, before);
  await handle.release();
});

test('renewing no more often than the ttl is refused', async () => {
  await assert.rejects(
    client().holdModel('qwen4-35b-a3b', { ttlS: 10, renewEveryS: 10 }),
    CrucibleConfigError,
  );
});
