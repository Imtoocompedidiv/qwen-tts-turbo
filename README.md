# Qwen TTS Turbo

A streaming server for [Qwen3-TTS 1.7B](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice). It sends the first playable audio 11 ms after receiving a sentence on an RTX 5090, and 16 ms after on an H100.

The speed starts from a CUDA kernel written by others: [AlpinDale](https://github.com/AlpinDale/qwen_megakernel) fused a whole transformer into one persistent kernel, and [Jayanth Kumar Morem](https://github.com/jayanth-kumar-morem/qwen-megakernel-tts) adapted it to Qwen3-TTS. This repository fixes a deadlock in that kernel and builds the service around it: caches, streaming, supervision, deployment and load tests.

Listen: [French](samples/fr_vivian.wav) · [French, soft voice](samples/fr_serena_doux.wav) · [English](samples/en_dylan.wav) · [German](samples/de_vivian.wav) · [Spanish](samples/es_vivian.wav) · [Italian](samples/it_vivian.wav) · [Portuguese](samples/pt_vivian.wav)

## Measurements

Median time to first audio, taken in March 2026 on rented machines with `deploy/benchmark_ws.py` and `deploy/stress_test.py`. The clock starts when the server receives the request and stops when the first chunk leaves. The network comes on top: about 60 ms from France to the data centre used.

| GPU | 16-bit PCM | Raw codec tokens | Load test |
|---|---|---|---|
| RTX 5090 | 11 ms | 4 ms | |
| H100 SXM | 16 ms | 5 ms | 500 requests, no error, 1 MB of memory drift |
| A100 SXM | about 25 ms | about 16 ms | |

The text is always encoded before the first chunk leaves. Skipping that step gives a better figure and a first frame that ignores the sentence, so the server never does it. The time does not grow with the text: it stays constant from 1 to 45 words.

On an RTX 5090, those 11 ms split into 0.3 ms to sample the first token, 3 ms for the predictor and about 7 ms for the vocoder.

## The deadlock

Qwen3-TTS produces 16 codebook tokens per frame. A small five-layer transformer, the predictor, computes 15 of them one after the other, 12.5 times per second of speech. Launched the usual way, that is about 70 CUDA kernels per step. The fused kernel stays on the GPU for all 15 steps, and its blocks wait for each other at a barrier in device memory.

Under load, the kernel sometimes never returned. Block 0 reset the barrier at the start of each launch, but nothing stopped the other blocks from reading it first. They could see the value left by the previous launch, take the barrier as already open and walk through it. The remaining blocks then waited for ever.

The fix is in [`csrc/kernel.cu`](csrc/kernel.cu):

- the host clears the four synchronisation words with `cudaMemsetAsync`, on the same stream, before each launch;
- the resets inside the kernel use `atomicExch` followed by an acquire-release fence;
- the spin loops sleep 32 ns after 64 turns, which leaves the memory bus to the blocks still working.

The larger kernel, which runs the 28-layer talker, still deadlocks on data-centre GPUs. It is kept in [`csrc/kernel_talker.cu`](csrc/kernel_talker.cu) and switched off. The talker uses CUDA graphs instead.

A service cannot rest on a kernel that may hang, so three guards stand behind the fix.

| Guard | What it does | Delay |
|---|---|---|
| Frame timeout | Abandons a frame that does not come. After three failures, the fused kernel is switched off and CUDA graphs take over | 10 s |
| Watchdog thread | Ends the process when no frame has come out | 15 s |
| `start.sh` | Asks `/health`, then kills and restarts the server | 30 s |

## The rest of the time

- **Voices ready in advance.** The attention cache is computed at start-up for 480 combinations of 6 voices, 10 languages and 8 tones, which saves about 50 ms per request. A tone written in free text is prepared in the background at its first use, then kept.
- **Text encoded alongside.** The encoding runs on its own CUDA stream while the attention cache is restored and the first token sampled. The two are joined before the first chunk leaves.
- **Warm vocoder.** The first decoding costs about 10 ms more than the next ones, so it happens at start-up.
- **Start-up.** Downloading the model and compiling the kernels run in parallel. On a first start, 12 combinations are prepared instead of 480, and the server answers after about 20 s.

## Path of a request

```
Request → [input validation] → [TTFP timer start]
  → generate_cached_codec:
      [TTH on background CUDA stream] ─── overlaps with ───▶
      [KV cache lookup + restore] → [sample from cached logits]
      → [TTH sync] → [megakernel predictor 15 steps]
      → yield first codec frame (text-conditioned)
  → generate_cached_streaming (PCM only):
      [speech_tokenizer.decode] → yield first PCM chunk
  → [async frame loop with run_in_executor + wait_for timeout]
```

## Quick start

### 1. Configure

```bash
cp .env.example .env
# Edit .env with your RunPod API key
```

### 2. Deploy

```bash
pip install websockets
export $(cat .env | xargs)
python deploy/launch.py
```

### 3. Benchmark

```bash
python deploy/benchmark_ws.py ws://IP:PORT/ws/tts
python deploy/stress_test.py ws://IP:PORT/ws/tts http://IP:PORT
```

### 4. Stop

```bash
python deploy/launch.py --stop
```

## WebSocket protocol

Connect to `ws://IP:PORT/ws/tts`. If `TTS_API_KEY` is set, send auth first:

```json
{"auth": "your-api-key"}
```

TTS request:

```json
{
  "input": "Bonjour, comment puis-je vous aider ?",
  "voice": "Vivian",
  "language": "French",
  "instruct": "Voix douce et rassurante",
  "chunk_size": 1
}
```

Server responds with binary frames (16-bit PCM at 24kHz), then a final JSON:

```json
{"done": true, "ttfp_ms": 11.2, "total_ms": 1450, "chunks": 85}
```

For codec raw mode, add `"codec": true` to the request.

### Voice cloning

```json
{
  "input": "Text to speak in the cloned voice",
  "language": "French",
  "ref_audio": "<base64-encoded WAV>",
  "ref_text": "Transcript of the reference audio",
  "clone_id": "my-voice"
}
```

### Modes

| Mode | `codec` | First frame | Server TTFP (RTX 5090) |
|------|---------|-------------|----------------------|
| PCM audio | `false` (default) | 16-bit PCM at 24kHz | **11ms** |
| Codec raw | `true` | 16 int16 codec tokens (32 bytes) | **4ms** |

## Files

| Path | Role |
|---|---|
| `deploy/runpod_server.py` | HTTP and WebSocket interface |
| `deploy/server/engine.py` | model, kernels, caches and generation |
| `deploy/server/monitoring.py` | metrics, watchdog and fallback |
| `deploy/start.sh` | supervised start, restarts |
| `deploy/launch.py` | rents a RunPod machine and deploys to it |
| `deploy/benchmark_ws.py`, `deploy/stress_test.py` | the measurements above |
| `deploy/robust_client.py` | client that sends a second request when the first is slow, and keeps a local cache |
| `csrc/` | CUDA kernels and their PyTorch bindings |
| `deploy/industrial/` | builds of the kernels, weight loading, INT8 patch |

## Requirements

The client needs Python 3.10 and `websockets`. The server is deployed on the image `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04` and installs the rest itself. The fused kernel needs an RTX 5090, H100, H200 or B200. Older cards, from the A100 to the RTX 4090, use CUDA graphs without any setting.

## Credits

- [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice), the model, by the Qwen team.
- [qwen_megakernel](https://github.com/AlpinDale/qwen_megakernel) by AlpinDale, the fused kernel, itself based on [MegaQwen](https://github.com/Infatoshi/MegaQwen) by Elliot Arledge.
- [qwen-megakernel-tts](https://github.com/jayanth-kumar-morem/qwen-megakernel-tts) by Jayanth Kumar Morem, the adaptation to Qwen3-TTS. `csrc/kernel.cu`, `csrc/torch_bindings.cpp` and `deploy/industrial/model_tts.py` come from it, and `csrc/kernel_talker.cu` is derived from it.

MIT licence. The copyright notices of the original authors are in [LICENSE](LICENSE).
