import 'dotenv/config';
import express from 'express';
import http from 'http';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Modality } from '@google/genai';
import type { LiveServerMessage, Session } from '@google/genai';
import { WebSocket, WebSocketServer } from 'ws';
import type { RawData } from 'ws';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const LIVE_MODEL = 'gemini-3.8-live';
const SYSTEM_INSTRUCTION =
  'You are a voice agent on a live phone call. When the call connects, immediately speak: "Hi, I\'m a demo voice agent." After that, answer every single question the caller asks directly, naturally, and concisely in 1 to 3 short spoken sentences.';
const CONNECT_TIMEOUT_MS = 15000;

interface ClientAudioMessage {
  type?: string;
  data?: string;
}

function getErrorReason(err: unknown, fallback: string): string {
  if (err instanceof Error && err.message.trim()) {
    return err.message.trim();
  }
  if (typeof err === 'string' && err.trim()) {
    return err.trim();
  }
  return fallback;
}

async function startServer(): Promise<void> {
  const app = express();
  const server = http.createServer(app);

  app.get('/api/health', (_req, res) => {
    res.json({ status: 'ok', live: true });
  });

  const wss = new WebSocketServer({
    server,
    path: '/api/live',
    perMessageDeflate: false,
  });

  wss.on('connection', async (clientWs: WebSocket, req) => {
    req.socket?.setNoDelay?.(true);
    const apiKey = process.env.GEMINI_API_KEY?.trim();

    const sendToClient = (payload: Record<string, unknown>) => {
      if (clientWs.readyState === WebSocket.OPEN) {
        clientWs.send(JSON.stringify(payload));
      }
    };

    if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
      const msg = 'Server is missing GEMINI_API_KEY.';
      console.error(`[LiveServer] ${msg}`);
      sendToClient({ type: 'error', message: msg });
      clientWs.close(1008, msg);
      return;
    }

    let session: Session | null = null;
    let clientClosed = false;
    let sessionReady = false;
    let settled = false;
    let timeoutId: ReturnType<typeof setTimeout> | undefined;

    clientWs.on('message', (raw: RawData, isBinary: boolean) => {
      if (!sessionReady || !session) return;
      try {
        if (isBinary) {
          const buf = Buffer.isBuffer(raw)
            ? raw
            : Array.isArray(raw)
              ? Buffer.concat(raw)
              : Buffer.from(raw);
          if (buf.byteLength > 0) {
            session.sendRealtimeInput({
              audio: {
                data: buf.toString('base64'),
                mimeType: 'audio/pcm;rate=16000',
              },
            });
          }
          return;
        }

        const parsed = JSON.parse(raw.toString()) as ClientAudioMessage;
        if (
          parsed.type === 'audio' &&
          typeof parsed.data === 'string' &&
          parsed.data.length > 0
        ) {
          session.sendRealtimeInput({
            audio: {
              data: parsed.data,
              mimeType: 'audio/pcm;rate=16000',
            },
          });
        }
      } catch (err) {
        console.error('[LiveServer] Failed to forward client audio:', err);
      }
    });

    clientWs.on('close', () => {
      clientClosed = true;
      if (timeoutId !== undefined) {
        clearTimeout(timeoutId);
        timeoutId = undefined;
      }
      if (session) {
        const activeSession = session;
        session = null;
        try {
          activeSession.close();
        } catch {
          // Ignore close errors
        }
      }
    });

    clientWs.on('error', (err) => {
      console.error('[LiveServer] Client WebSocket error:', err);
    });

    try {
      const ai = new GoogleGenAI({
        apiKey,
        httpOptions: {
          headers: {
            'User-Agent': 'aistudio-build',
          },
        },
      });

      let rejectConnect!: (err: Error) => void;
      const connectAbortPromise = new Promise<never>((_, reject) => {
        rejectConnect = (err: Error) => {
          if (!settled) {
            settled = true;
            reject(err);
          }
        };
      });

      timeoutId = setTimeout(() => {
        rejectConnect(new Error('Connection timed out waiting for Gemini Live API.'));
      }, CONNECT_TIMEOUT_MS);

      const sessionPromise = ai.live.connect({
        model: LIVE_MODEL,
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: { voiceName: 'Zephyr' },
            },
          },
          systemInstruction: SYSTEM_INSTRUCTION,
        },
        callbacks: {
          onopen: () => {
            console.debug('[LiveServer] Upstream Gemini Live WebSocket opened.');
          },
          onmessage: (message: LiveServerMessage) => {
            if (clientClosed) return;

            if (message.serverContent?.interrupted) {
              sendToClient({ type: 'interrupted' });
            }

            const parts = message.serverContent?.modelTurn?.parts ?? [];
            for (const part of parts) {
              if (part.inlineData?.data && clientWs.readyState === WebSocket.OPEN) {
                clientWs.send(Buffer.from(part.inlineData.data, 'base64'));
              }
            }

            if (message.serverContent?.turnComplete) {
              sendToClient({ type: 'turnComplete' });
            }
          },
          onerror: (event: ErrorEvent) => {
            console.error('[LiveServer] Upstream Gemini Live error:', event);
            const reason =
              event.message ||
              (event.error instanceof Error ? event.error.message : '') ||
              'Gemini Live WebSocket error.';
            if (!settled) {
              rejectConnect(new Error(reason));
            } else if (!clientClosed) {
              sendToClient({ type: 'error', message: reason });
              if (clientWs.readyState === WebSocket.OPEN) {
                clientWs.close(1011, reason.slice(0, 120));
              }
            }
          },
          onclose: (event: CloseEvent) => {
            console.warn('[LiveServer] Upstream Gemini Live closed:', {
              code: event.code,
              reason: event.reason,
              wasClean: event.wasClean,
            });
            const reason =
              event.reason?.trim() ||
              (event.code ? `Connection closed (code ${event.code}).` : 'Connection closed.');
            if (!settled) {
              rejectConnect(new Error(reason));
            } else if (!clientClosed) {
              sendToClient({ type: 'error', message: reason });
              if (clientWs.readyState === WebSocket.OPEN) {
                clientWs.close(1000, reason.slice(0, 120));
              }
            }
          },
        },
      });

      const liveSession = await Promise.race([sessionPromise, connectAbortPromise]);
      settled = true;
      if (timeoutId !== undefined) {
        clearTimeout(timeoutId);
        timeoutId = undefined;
      }

      if (clientClosed || clientWs.readyState !== WebSocket.OPEN) {
        try {
          liveSession.close();
        } catch {
          // Ignore close errors
        }
        return;
      }

      session = liveSession;
      sessionReady = true;
      sendToClient({ type: 'ready' });

      liveSession.sendClientContent({
        turns: [{ role: 'user', parts: [{ text: '[Call connected]' }] }],
        turnComplete: true,
      });
    } catch (err) {
      settled = true;
      if (timeoutId !== undefined) {
        clearTimeout(timeoutId);
        timeoutId = undefined;
      }
      const message = getErrorReason(err, 'Failed to connect to Gemini Live API.');
      console.error('[LiveServer] Live session setup failed:', err);
      if (!clientClosed) {
        sendToClient({ type: 'error', message });
        if (clientWs.readyState === WebSocket.OPEN) {
          clientWs.close(1011, message.slice(0, 120));
        }
      }
    }
  });

  const isProduction =
    process.env.NODE_ENV === 'production' || process.env.RENDER === 'true';

  if (!isProduction) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  server.listen(PORT, '0.0.0.0', () => {
    console.log(`Server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
