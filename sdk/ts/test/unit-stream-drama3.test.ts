/**
 * `stream({history, anchors})` — a Drama 3 stream's history and anchors (CRU-90), against an
 * in-process `node:http` fixture: what the open sends, and the `render_options` it answers.
 *
 * Run: `npm run build && npm run build:test && node --test build/test/unit-stream-drama3.test.js`.
 */

import assert from 'node:assert/strict';
import { createServer, type Server, type ServerResponse } from 'node:http';
import { AddressInfo } from 'node:net';
import { after, before, test } from 'node:test';

import { CrucibleClient, CrucibleError, CrucibleProtocolError, type TtsStreamSession } from '../src/index.js';

const SESSION = {
  session_id: 'd3d3',
  voice: 'narrator-ft',
  fingerprint: 'narrator-ft@0123456789abcdef0123456789abcdef01234567',
  sample_rate: 44100,
  backend: 'cuda-linux',
  queue_session_id: 'ses-stream',
  queue_session_opened_for_stream: true,
};
const READY = { voice: SESSION.voice, fingerprint: SESSION.fingerprint, sample_rate: 44100, backend: 'cuda-linux' };

let opened: unknown = SESSION;
let sent: string[] = [];
let server: Server;
let base = '';

function json(response: ServerResponse, status: number, body: unknown): void {
  response.writeHead(status, { 'Content-Type': 'application/json' });
  response.end(JSON.stringify(body));
}

before(async () => {
  server = createServer((request, response) => {
    const chunks: Buffer[] = [];
    request.on('data', (chunk: Buffer) => chunks.push(chunk));
    request.on('end', () => {
      const path = request.url ?? '';
      if (path === '/v1/tts/stream' && request.method === 'POST') {
        sent.push(Buffer.concat(chunks).toString('utf8'));
        json(response, 201, opened);
        return;
      }
      if (path.endsWith('/events')) {
        response.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-store' });
        response.write(`id: 1\nevent: ready\ndata: ${JSON.stringify(READY)}\n\n`);
        response.end(`id: 2\nevent: closed\ndata: ${JSON.stringify({ reason: 'done' })}\n\n`);
        return;
      }
      json(response, 200, { session_id: SESSION.session_id, closed: true });
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});

after(async () => {
  await new Promise<void>((resolve) => server.close(() => resolve()));
});

function client(): CrucibleClient {
  return new CrucibleClient({ url: base, token: 'the-token', clientName: 'unit-stream-drama3' });
}

async function drain(session: TtsStreamSession): Promise<void> {
  for await (const _event of session) {
    // nothing to keep
  }
}

test('history and anchors ride the open; the answer reports what was used', async () => {
  sent = [];
  opened = {
    ...SESSION,
    render_options: {
      history: { value: 'anchor', source: 'request' },
      anchors: { value: 1, source: 'request', available: 5, used: 1 },
    },
  };
  const session = await client().stream({
    voice: 'narrator-ft', language: 'en', history: 'anchor', anchors: 1,
  });
  assert.deepEqual(JSON.parse(sent[0]!), {
    voice: 'narrator-ft', language: 'en', history: 'anchor', anchors: 1,
  });
  assert.deepEqual(session.renderOptions, {
    history: { value: 'anchor', source: 'request' },
    anchors: { value: 1, source: 'request', available: 5, used: 1 },
  });
  await drain(session);
});

test('left out, nothing is sent, and an answer without render_options is null', async () => {
  sent = [];
  opened = SESSION;
  const session = await client().stream({ voice: 'narrator-ft', language: 'en' });
  assert.deepEqual(JSON.parse(sent[0]!), { voice: 'narrator-ft', language: 'en' });
  assert.equal(session.renderOptions, null);
  await drain(session);
  opened = { ...SESSION, render_options: null };
  const higgs = await client().stream({ voice: 'narrator-ft', language: 'en', anchors: 'all' });
  assert.equal(JSON.parse(sent[1]!).anchors, 'all');
  assert.equal(higgs.renderOptions, null);
  await drain(higgs);
});

test('a history a stream cannot do, or a bad anchors, is refused before anything is sent', async () => {
  sent = [];
  for (const options of [
    { history: 'anchor+recent' },
    { history: 'previous' },
    { anchors: -1 },
    { anchors: 1.5 },
    { anchors: 'max' },
  ]) {
    await assert.rejects(
      () => client().stream({ voice: 'narrator-ft', language: 'en', ...options } as never),
      (error: unknown) => error instanceof CrucibleError && !(error instanceof CrucibleProtocolError),
    );
  }
  assert.equal(sent.length, 0);
});

test('a render_options of the wrong shape is a protocol error', async () => {
  opened = { ...SESSION, render_options: { history: { value: 'anchor+recent', source: 'request' },
    anchors: { value: 1, source: 'request', available: 1, used: 1 } } };
  await assert.rejects(
    () => client().stream({ voice: 'narrator-ft', language: 'en' }),
    (error: unknown) => error instanceof CrucibleProtocolError,
  );
});
