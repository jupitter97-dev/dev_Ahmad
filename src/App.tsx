import { useCallback, useEffect, useRef, useState } from 'react';
import type { LiveServerMessage, Session } from '@google/genai';
import { Mic } from 'lucide-react';
import {
  arrayBufferToBase64,
  base64ToArrayBuffer,
  pcm16BufferToFloat32,
  resampleAndConvertToInt16,
  resampleFloat32,
} from './lib/audio';

type CallStatus = 'idle' | 'connecting' | 'listening' | 'speaking' | 'error';

interface ServerControlMessage {
  type?: 'ready' | 'interrupted' | 'turnComplete' | 'error';
  message?: string;
}

const LIVE_MODEL = 'gemini-3.8-live';
const SYSTEM_INSTRUCTION =
  'You are a voice agent on a live phone call. When the call connects, immediately speak: "Hi, I\'m a demo voice agent." After that, answer every single question the caller asks directly, naturally, and concisely in 1 to 3 short spoken sentences.';
const CONNECT_TIMEOUT_MS = 15000;
const HEALTH_TIMEOUT_MS = 1500;
const INITIAL_FALLBACK_BUFFER_SEC = 0.12;
const IDLE_STATUS_DEBOUNCE_MS = 220;

function createAudioContext(
  AudioContextCtor: typeof AudioContext,
  preferredSampleRate: number
): AudioContext {
  try {
    return new AudioContextCtor({ sampleRate: preferredSampleRate });
  } catch {
    return new AudioContextCtor();
  }
}

function sanitizeApiKey(raw: unknown): string {
  if (typeof raw !== 'string') return '';
  const cleaned = raw.trim().replace(/^['"]+|['"]+$/g, '').trim();
  if (!cleaned || cleaned === 'MY_GEMINI_API_KEY') return '';
  return cleaned;
}

function resolveStaticApiKey(): string {
  const viteGeminiKey = sanitizeApiKey(import.meta.env.VITE_GEMINI_API_KEY);
  if (viteGeminiKey) {
    return viteGeminiKey;
  }

  const viteApiKey = sanitizeApiKey(import.meta.env.VITE_API_KEY);
  if (viteApiKey) {
    return viteApiKey;
  }

  return '';
}

async function isServerBackendAvailable(): Promise<boolean> {
  try {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS);
    const res = await fetch('/api/health', {
      method: 'GET',
      cache: 'no-store',
      signal: controller.signal,
    });
    window.clearTimeout(timer);

    if (!res.ok) return false;
    const contentType = res.headers.get('content-type') || '';
    if (!contentType.includes('application/json')) return false;

    const data = (await res.json()) as { status?: string; live?: boolean };
    return data?.status === 'ok' && data?.live === true;
  } catch {
    return false;
  }
}

function formatErrorMessage(err: unknown): string {
  if (err instanceof DOMException) {
    if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
      return 'Microphone permission denied.';
    }
    if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
      return 'No microphone device found.';
    }
    if (err.name === 'NotReadableError') {
      return 'Microphone is already in use by another app.';
    }
    return err.message || err.name;
  }
  if (err instanceof Error) {
    return err.message || 'Connection failed.';
  }
  if (typeof err === 'string' && err.trim()) {
    return err.trim();
  }
  return 'Connection failed.';
}

export default function App() {
  const [status, setStatus] = useState<CallStatus>('idle');
  const [errorMessage, setErrorMessage] = useState<string>('');

  const statusRef = useRef<CallStatus>('idle');
  const callTokenRef = useRef<number>(0);
  const wsRef = useRef<WebSocket | null>(null);
  const sessionRef = useRef<Session | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const inputCtxRef = useRef<AudioContext | null>(null);
  const outputCtxRef = useRef<AudioContext | null>(null);
  const sourceNodeRef = useRef<MediaStreamAudioSourceNode | null>(null);
  const captureWorkletRef = useRef<AudioWorkletNode | null>(null);
  const processorNodeRef = useRef<ScriptProcessorNode | null>(null);
  const playerWorkletRef = useRef<AudioWorkletNode | null>(null);
  const silentGainRef = useRef<GainNode | null>(null);
  const activeAudioSourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
  const nextPlayTimeRef = useRef<number>(0);
  const idleDebounceRef = useRef<number | undefined>(undefined);
  const intentionalCloseRef = useRef<boolean>(false);
  const isStreamingRef = useRef<boolean>(false);

  const updateStatus = useCallback((nextStatus: CallStatus) => {
    if (statusRef.current !== nextStatus) {
      statusRef.current = nextStatus;
      setStatus(nextStatus);
    }
  }, []);

  const clearIdleDebounce = useCallback(() => {
    if (idleDebounceRef.current !== undefined) {
      window.clearTimeout(idleDebounceRef.current);
      idleDebounceRef.current = undefined;
    }
  }, []);

  const stopAllPlayback = useCallback(() => {
    clearIdleDebounce();
    if (playerWorkletRef.current) {
      try {
        playerWorkletRef.current.port.postMessage({ type: 'clear' });
      } catch {
        // Ignore worklet port errors during teardown
      }
    }
    for (const source of activeAudioSourcesRef.current) {
      try {
        source.onended = null;
        source.stop();
        source.disconnect();
      } catch {
        // Ignore already stopped audio nodes
      }
    }
    activeAudioSourcesRef.current.clear();
    nextPlayTimeRef.current = 0;
  }, [clearIdleDebounce]);

  const flushPlayback = useCallback(() => {
    if (playerWorkletRef.current) {
      try {
        playerWorkletRef.current.port.postMessage({ type: 'flush' });
      } catch {
        // Ignore worklet port errors
      }
    }
  }, []);

  const cleanupResources = useCallback(() => {
    isStreamingRef.current = false;
    stopAllPlayback();

    if (captureWorkletRef.current) {
      try {
        captureWorkletRef.current.port.onmessage = null;
        captureWorkletRef.current.disconnect();
      } catch {
        // Ignore disconnect errors
      }
      captureWorkletRef.current = null;
    }

    if (processorNodeRef.current) {
      try {
        processorNodeRef.current.onaudioprocess = null;
        processorNodeRef.current.disconnect();
      } catch {
        // Ignore disconnect errors
      }
      processorNodeRef.current = null;
    }

    if (playerWorkletRef.current) {
      try {
        playerWorkletRef.current.port.onmessage = null;
        playerWorkletRef.current.disconnect();
      } catch {
        // Ignore disconnect errors
      }
      playerWorkletRef.current = null;
    }

    if (silentGainRef.current) {
      try {
        silentGainRef.current.disconnect();
      } catch {
        // Ignore disconnect errors
      }
      silentGainRef.current = null;
    }

    if (sourceNodeRef.current) {
      try {
        sourceNodeRef.current.disconnect();
      } catch {
        // Ignore disconnect errors
      }
      sourceNodeRef.current = null;
    }

    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        try {
          track.stop();
        } catch {
          // Ignore track stop errors
        }
      }
      streamRef.current = null;
    }

    if (sessionRef.current) {
      const activeSession = sessionRef.current;
      sessionRef.current = null;
      try {
        activeSession.close();
      } catch {
        // Ignore session close errors
      }
    }

    if (wsRef.current) {
      const ws = wsRef.current;
      wsRef.current = null;
      try {
        ws.onopen = null;
        ws.onmessage = null;
        ws.onerror = null;
        ws.onclose = null;
        if (
          ws.readyState === WebSocket.OPEN ||
          ws.readyState === WebSocket.CONNECTING
        ) {
          ws.close(1000, 'Call ended');
        }
      } catch {
        // Ignore WebSocket close errors
      }
    }

    if (inputCtxRef.current) {
      const ctx = inputCtxRef.current;
      inputCtxRef.current = null;
      if (ctx.state !== 'closed') {
        void ctx.close().catch(() => {});
      }
    }

    if (outputCtxRef.current) {
      const ctx = outputCtxRef.current;
      outputCtxRef.current = null;
      if (ctx.state !== 'closed') {
        void ctx.close().catch(() => {});
      }
    }
  }, [stopAllPlayback]);

  useEffect(() => {
    return () => {
      callTokenRef.current += 1;
      intentionalCloseRef.current = true;
      cleanupResources();
    };
  }, [cleanupResources]);

  const handlePlayPcmBuffer = useCallback(
    (pcmBuffer: ArrayBuffer, token: number) => {
      if (token !== callTokenRef.current) return;
      const outputCtx = outputCtxRef.current;
      if (!outputCtx || outputCtx.state === 'closed') return;

      if (outputCtx.state === 'suspended') {
        void outputCtx.resume().catch((err) => {
          console.error('[VoiceCall] Failed to resume output AudioContext:', err);
        });
      }

      const rawFloat32 = pcm16BufferToFloat32(pcmBuffer);
      if (rawFloat32.length === 0) return;

      const playerWorklet = playerWorkletRef.current;
      if (playerWorklet) {
        const samples =
          outputCtx.sampleRate !== 24000
            ? resampleFloat32(rawFloat32, 24000, outputCtx.sampleRate)
            : rawFloat32;
        playerWorklet.port.postMessage({ type: 'audio', samples }, [samples.buffer]);
        return;
      }

      // Fallback AudioBufferSourceNode scheduler with 120ms jitter prebuffer
      const audioBuffer = outputCtx.createBuffer(1, rawFloat32.length, 24000);
      audioBuffer.getChannelData(0).set(rawFloat32);

      const source = outputCtx.createBufferSource();
      source.buffer = audioBuffer;
      source.connect(outputCtx.destination);

      const now = outputCtx.currentTime;
      const startTime =
        nextPlayTimeRef.current > now
          ? nextPlayTimeRef.current
          : now + INITIAL_FALLBACK_BUFFER_SEC;
      nextPlayTimeRef.current = startTime + audioBuffer.duration;

      activeAudioSourcesRef.current.add(source);
      clearIdleDebounce();
      updateStatus('speaking');

      source.onended = () => {
        activeAudioSourcesRef.current.delete(source);
        try {
          source.disconnect();
        } catch {
          // Ignore disconnect errors
        }
        if (
          token === callTokenRef.current &&
          isStreamingRef.current &&
          activeAudioSourcesRef.current.size === 0
        ) {
          clearIdleDebounce();
          idleDebounceRef.current = window.setTimeout(() => {
            if (
              token === callTokenRef.current &&
              isStreamingRef.current &&
              activeAudioSourcesRef.current.size === 0
            ) {
              updateStatus('listening');
            }
          }, IDLE_STATUS_DEBOUNCE_MS);
        }
      };

      source.start(startTime);
    },
    [clearIdleDebounce, updateStatus]
  );

  const attachMicCapture = useCallback(
    (
      token: number,
      inputCtx: AudioContext,
      stream: MediaStream,
      hasCaptureWorklet: boolean,
      onPcmChunk: (pcmBuffer: ArrayBuffer) => void
    ) => {
      const sourceNode = inputCtx.createMediaStreamSource(stream);
      const silentGain = inputCtx.createGain();
      silentGain.gain.value = 0;

      sourceNodeRef.current = sourceNode;
      silentGainRef.current = silentGain;

      if (hasCaptureWorklet) {
        const captureNode = new AudioWorkletNode(inputCtx, 'pcm-capture-processor');
        captureNode.port.onmessage = (audioEvent: MessageEvent<ArrayBuffer>) => {
          if (token !== callTokenRef.current || !isStreamingRef.current) return;
          onPcmChunk(audioEvent.data);
        };
        captureWorkletRef.current = captureNode;
        sourceNode.connect(captureNode);
        captureNode.connect(silentGain);
        silentGain.connect(inputCtx.destination);
      } else {
        const processorNode = inputCtx.createScriptProcessor(2048, 1, 1);
        processorNode.onaudioprocess = (audioEvent: AudioProcessingEvent) => {
          if (token !== callTokenRef.current || !isStreamingRef.current) return;
          const channelData = audioEvent.inputBuffer.getChannelData(0);
          const pcm16 = resampleAndConvertToInt16(
            channelData,
            inputCtx.sampleRate,
            16000
          );
          if (pcm16.length > 0) {
            onPcmChunk(pcm16.buffer as ArrayBuffer);
          }
        };
        processorNodeRef.current = processorNode;
        sourceNode.connect(processorNode);
        processorNode.connect(silentGain);
        silentGain.connect(inputCtx.destination);
      }
    },
    []
  );

  const endCall = useCallback(() => {
    callTokenRef.current += 1;
    intentionalCloseRef.current = true;
    cleanupResources();
    setErrorMessage('');
    updateStatus('idle');
  }, [cleanupResources, updateStatus]);

  const failCall = useCallback(
    (token: number, err: unknown) => {
      if (token !== callTokenRef.current) return;
      const message = formatErrorMessage(err);
      console.error('[VoiceCall] Call error:', err);
      callTokenRef.current += 1;
      intentionalCloseRef.current = true;
      cleanupResources();
      setErrorMessage(message);
      updateStatus('error');
    },
    [cleanupResources, updateStatus]
  );

  const startCall = useCallback(async () => {
    const token = ++callTokenRef.current;
    intentionalCloseRef.current = false;
    setErrorMessage('');
    updateStatus('connecting');

    let timeoutId: number | undefined;

    try {
      const AudioContextCtor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext })
          .webkitAudioContext;

      if (!AudioContextCtor) {
        throw new Error('Web Audio API is not supported in this browser.');
      }

      // Create and resume AudioContexts synchronously inside the click gesture
      const inputCtx = createAudioContext(AudioContextCtor, 16000);
      const outputCtx = createAudioContext(AudioContextCtor, 24000);
      inputCtxRef.current = inputCtx;
      outputCtxRef.current = outputCtx;

      const resumePromise = Promise.all([
        inputCtx.state === 'suspended' ? inputCtx.resume() : Promise.resolve(),
        outputCtx.state === 'suspended' ? outputCtx.resume() : Promise.resolve(),
      ]);

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Microphone access requires HTTPS or localhost.');
      }

      const captureWorkletLoad = inputCtx.audioWorklet
        ? inputCtx.audioWorklet
            .addModule('/pcm-capture-worklet.js')
            .then(() => true)
            .catch((err) => {
              console.warn('[VoiceCall] Capture AudioWorklet unavailable:', err);
              return false;
            })
        : Promise.resolve(false);

      const playerWorkletLoad = outputCtx.audioWorklet
        ? outputCtx.audioWorklet
            .addModule('/pcm-player-worklet.js')
            .then(() => true)
            .catch((err) => {
              console.warn('[VoiceCall] Player AudioWorklet unavailable:', err);
              return false;
            })
        : Promise.resolve(false);

      const [, stream, hasCaptureWorklet, hasPlayerWorklet, hasBackend] =
        await Promise.all([
          resumePromise,
          navigator.mediaDevices.getUserMedia({
            audio: {
              channelCount: 1,
              echoCancellation: true,
              noiseSuppression: true,
              autoGainControl: true,
            },
          }),
          captureWorkletLoad,
          playerWorkletLoad,
          isServerBackendAvailable(),
        ]);

      if (token !== callTokenRef.current) {
        for (const track of stream.getTracks()) {
          track.stop();
        }
        return;
      }

      streamRef.current = stream;

      if (hasPlayerWorklet && outputCtx.state !== 'closed') {
        const playerNode = new AudioWorkletNode(outputCtx, 'pcm-player-processor');
        playerNode.port.onmessage = (event: MessageEvent<{ type?: string }>) => {
          if (token !== callTokenRef.current) return;
          if (event.data?.type === 'playing') {
            clearIdleDebounce();
            updateStatus('speaking');
          } else if (event.data?.type === 'idle' && isStreamingRef.current) {
            clearIdleDebounce();
            idleDebounceRef.current = window.setTimeout(() => {
              if (token === callTokenRef.current && isStreamingRef.current) {
                updateStatus('listening');
              }
            }, IDLE_STATUS_DEBOUNCE_MS);
          }
        };
        playerNode.connect(outputCtx.destination);
        playerWorkletRef.current = playerNode;
      }

      if (hasBackend) {
        // Server-backed mode (AI Studio / Cloud Run / Node Express WebSocket)
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${window.location.host}/api/live`;
        const ws = new WebSocket(wsUrl);
        ws.binaryType = 'arraybuffer';
        wsRef.current = ws;

        let serverErrorReceived = '';
        let isReady = false;

        timeoutId = window.setTimeout(() => {
          if (!isReady && token === callTokenRef.current) {
            failCall(token, new Error('Connection timed out waiting for server.'));
          }
        }, CONNECT_TIMEOUT_MS);

        ws.onmessage = (event: MessageEvent<ArrayBuffer | string>) => {
          if (token !== callTokenRef.current) return;

          if (event.data instanceof ArrayBuffer) {
            handlePlayPcmBuffer(event.data, token);
            return;
          }

          let msg: ServerControlMessage;
          try {
            msg = JSON.parse(event.data) as ServerControlMessage;
          } catch {
            return;
          }

          if (msg.type === 'ready') {
            if (isReady) return;
            isReady = true;
            if (timeoutId !== undefined) {
              window.clearTimeout(timeoutId);
              timeoutId = undefined;
            }

            isStreamingRef.current = true;
            updateStatus('listening');

            attachMicCapture(
              token,
              inputCtx,
              stream,
              hasCaptureWorklet,
              (pcmBuffer) => {
                const activeWs = wsRef.current;
                if (!activeWs || activeWs.readyState !== WebSocket.OPEN) return;
                try {
                  activeWs.send(pcmBuffer);
                } catch (sendErr) {
                  console.error('[VoiceCall] Failed to send audio chunk:', sendErr);
                }
              }
            );
            return;
          }

          if (msg.type === 'interrupted') {
            stopAllPlayback();
            if (isStreamingRef.current) {
              updateStatus('listening');
            }
            return;
          }

          if (msg.type === 'turnComplete') {
            flushPlayback();
            return;
          }

          if (msg.type === 'error') {
            if (timeoutId !== undefined) {
              window.clearTimeout(timeoutId);
              timeoutId = undefined;
            }
            serverErrorReceived = msg.message?.trim() || 'Voice session error.';
            failCall(token, new Error(serverErrorReceived));
          }
        };

        ws.onerror = (event) => {
          console.error('[VoiceCall] WebSocket error:', event);
        };

        ws.onclose = (event: CloseEvent) => {
          if (timeoutId !== undefined) {
            window.clearTimeout(timeoutId);
            timeoutId = undefined;
          }
          if (token !== callTokenRef.current || intentionalCloseRef.current) {
            return;
          }
          const reason =
            serverErrorReceived ||
            event.reason?.trim() ||
            (event.code
              ? `Connection closed (code ${event.code}).`
              : 'WebSocket connection failed.');
          failCall(token, new Error(reason));
        };
      } else {
        // Static-host direct mode (e.g. Netlify without a Node backend)
        const apiKey = resolveStaticApiKey();
        if (!apiKey) {
          throw new Error(
            'Missing API key: set VITE_GEMINI_API_KEY (or GEMINI_API_KEY) in Netlify environment variables and redeploy.'
          );
        }

        const { GoogleGenAI, Modality } = await import('@google/genai');
        if (token !== callTokenRef.current) return;

        const ai = new GoogleGenAI({ apiKey });

        let settled = false;
        let rejectConnect!: (err: Error) => void;
        const connectAbortPromise = new Promise<never>((_, reject) => {
          rejectConnect = (err: Error) => {
            if (!settled) {
              settled = true;
              reject(err);
            }
          };
        });

        timeoutId = window.setTimeout(() => {
          rejectConnect(
            new Error('Connection timed out waiting for Gemini Live API.')
          );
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
              console.debug('[VoiceCall] Direct Gemini Live WebSocket opened.');
            },
            onmessage: (message: LiveServerMessage) => {
              if (token !== callTokenRef.current) return;

              if (message.serverContent?.interrupted) {
                stopAllPlayback();
                if (isStreamingRef.current) {
                  updateStatus('listening');
                }
              }

              const parts = message.serverContent?.modelTurn?.parts ?? [];
              for (const part of parts) {
                if (part.inlineData?.data) {
                  handlePlayPcmBuffer(
                    base64ToArrayBuffer(part.inlineData.data),
                    token
                  );
                }
              }

              if (message.serverContent?.turnComplete) {
                flushPlayback();
              }
            },
            onerror: (event: ErrorEvent) => {
              console.error('[VoiceCall] Direct Live API error:', event);
              const reason =
                event.message ||
                (event.error instanceof Error ? event.error.message : '') ||
                'Gemini Live WebSocket error.';
              if (!settled) {
                rejectConnect(new Error(reason));
              } else {
                failCall(token, new Error(reason));
              }
            },
            onclose: (event: CloseEvent) => {
              console.warn('[VoiceCall] Direct Live API closed:', {
                code: event.code,
                reason: event.reason,
                wasClean: event.wasClean,
              });
              const reason =
                event.reason?.trim() ||
                (event.code
                  ? `Connection closed (code ${event.code}).`
                  : 'Connection closed.');
              if (!settled) {
                rejectConnect(new Error(reason));
              } else if (!intentionalCloseRef.current) {
                failCall(token, new Error(reason));
              }
            },
          },
        });

        const session = await Promise.race([sessionPromise, connectAbortPromise]);
        settled = true;
        if (timeoutId !== undefined) {
          window.clearTimeout(timeoutId);
          timeoutId = undefined;
        }

        if (token !== callTokenRef.current) {
          try {
            session.close();
          } catch {
            // Ignore close errors
          }
          return;
        }

        sessionRef.current = session;
        isStreamingRef.current = true;
        updateStatus('listening');

        attachMicCapture(
          token,
          inputCtx,
          stream,
          hasCaptureWorklet,
          (pcmBuffer) => {
            const activeSession = sessionRef.current;
            if (!activeSession) return;
            try {
              activeSession.sendRealtimeInput({
                audio: {
                  data: arrayBufferToBase64(pcmBuffer),
                  mimeType: 'audio/pcm;rate=16000',
                },
              });
            } catch (sendErr) {
              console.error('[VoiceCall] Failed to send audio chunk:', sendErr);
            }
          }
        );

        session.sendClientContent({
          turns: [{ role: 'user', parts: [{ text: '[Call connected]' }] }],
          turnComplete: true,
        });
      }
    } catch (err) {
      if (timeoutId !== undefined) {
        window.clearTimeout(timeoutId);
      }
      failCall(token, err);
    }
  }, [
    attachMicCapture,
    clearIdleDebounce,
    failCall,
    flushPlayback,
    handlePlayPcmBuffer,
    stopAllPlayback,
    updateStatus,
  ]);

  const handleToggleCall = useCallback(() => {
    if (status === 'connecting' || status === 'listening' || status === 'speaking') {
      endCall();
    } else {
      void startCall();
    }
  }, [endCall, startCall, status]);

  const statusText =
    status === 'idle'
      ? 'Tap to talk'
      : status === 'connecting'
        ? 'Connecting...'
        : status === 'listening'
          ? 'Listening...'
          : status === 'speaking'
            ? 'Speaking...'
            : errorMessage || 'Connection failed.';

  const isActive =
    status === 'connecting' || status === 'listening' || status === 'speaking';

  const buttonClasses =
    status === 'speaking'
      ? 'bg-sky-500/15 border-sky-400/80 text-sky-300 shadow-[0_0_52px_-8px_rgba(56,189,248,0.55)] scale-105'
      : status === 'listening'
        ? 'bg-emerald-500/15 border-emerald-400/80 text-emerald-300 shadow-[0_0_44px_-8px_rgba(52,211,153,0.45)]'
        : status === 'connecting'
          ? 'bg-zinc-900 border-amber-400/60 text-amber-200 animate-pulse'
          : status === 'error'
            ? 'bg-zinc-900 border-red-500/60 text-zinc-200 hover:border-red-400/80 hover:bg-zinc-800/80'
            : 'bg-zinc-900 border-zinc-700/80 text-zinc-100 hover:bg-zinc-800 hover:border-zinc-500 shadow-[0_16px_40px_-12px_rgba(0,0,0,0.9)]';

  const labelClasses =
    status === 'error'
      ? 'text-red-400'
      : status === 'speaking'
        ? 'text-sky-300/90'
        : status === 'listening'
          ? 'text-emerald-300/90'
          : status === 'connecting'
            ? 'text-amber-200/80'
            : 'text-zinc-400';

  return (
    <main className="h-screen w-screen overflow-hidden bg-zinc-950 bg-[radial-gradient(circle_at_center,rgba(39,39,42,0.35)_0%,rgba(9,9,11,1)_68%)] flex items-center justify-center select-none">
      <div className="relative flex items-center justify-center">
        {status === 'listening' && (
          <span
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 rounded-full border border-emerald-400/35 animate-ping"
          />
        )}
        {status === 'speaking' && (
          <span
            aria-hidden="true"
            className="pointer-events-none absolute -inset-2 rounded-full border border-sky-400/30 animate-pulse"
          />
        )}
        <button
          type="button"
          onClick={handleToggleCall}
          aria-label={isActive ? 'End call' : 'Start call'}
          aria-pressed={isActive}
          className={`relative flex h-24 w-24 sm:h-28 sm:w-28 items-center justify-center rounded-full border transition-all duration-300 focus:outline-none focus-visible:ring-2 focus-visible:ring-zinc-400/60 cursor-pointer active:scale-95 ${buttonClasses}`}
        >
          <Mic className="h-9 w-9 sm:h-10 sm:w-10 stroke-[1.75]" />
        </button>

        <p
          role="status"
          aria-live="polite"
          className={`absolute top-full mt-6 w-72 sm:w-96 text-center text-xs font-medium tracking-wide leading-relaxed ${labelClasses}`}
        >
          {statusText}
        </p>
      </div>
    </main>
  );
}
