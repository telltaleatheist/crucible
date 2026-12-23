/** Unit tests for `ocr()` (`POST /v1/ocr`): the wire body names no model, and the reply's reading. */

import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { AddressInfo } from 'node:net';
import { test } from 'node:test';

import { CrucibleClient, CrucibleConfigError } from '../src/index.js';

test('ocr sends the image alone and reads the regions', async () => {
  const sent: Array<{ path: string; body: Record<string, unknown> }> = [];
  let answer: Record<string, unknown> = {};
  const server = createServer((request, response) => {
    let text = '';
    request.on('data', (chunk) => (text += chunk));
    request.on('end', () => {
      sent.push({ path: request.url ?? '', body: JSON.parse(text) });
      response.writeHead(200, { 'Content-Type': 'application/json' });
      response.end(JSON.stringify(answer));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  try {
    const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
    const client = new CrucibleClient({ url, token: 't', clientName: 'unit-ocr' });
    const page = { model: 'dots-mocr', width: 10, height: 20, truncated: false, raw: '[]' };
    answer = { ...page, problem: null, regions: [{ category: 'Picture', box: [1, 2, 3, 4], text: null }] };
    const read = await client.ocr({ image: 'aGk=' });
    assert.equal(sent[0]?.path, '/v1/ocr');
    assert.equal(sent[0]?.body['image'], 'aGk=');
    assert.ok(!('model' in (sent[0]?.body ?? {})));
    assert.equal(read.model, 'dots-mocr');
    assert.deepEqual(read.regions, [{ category: 'Picture', box: [1, 2, 3, 4], text: null }]);
    answer = { ...page, truncated: true, problem: 'cut off', regions: null };
    const cut = await client.ocr({ image: 'aGk=' });
    assert.equal(cut.regions, null);
    assert.equal(cut.problem, 'cut off');
    await assert.rejects(client.ocr({} as never), CrucibleConfigError);
  } finally {
    server.close();
  }
});
