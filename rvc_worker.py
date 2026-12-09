"""rvc_worker.py - headless real-time RVC voice conversion, driven by VoiceBox.

A faithful port of RVC-beta0717's gui_v1.py streaming loop with the GUI
stripped out: mic -> RVC model (Arthur Morgan & friends) -> virtual cable.

MUST be run with RVC's own bundled interpreter and cwd set to the RVC folder
(hubert_base.pt / rmvpe.pt / config.py are resolved from cwd):

    <RVC>\\runtime\\python.exe rvc_worker.py --pth weights\\ArthurMorgan.pth ^
        --index <path.index> --output-device "CABLE Input"

Status protocol on stdout (read by VoiceBox):  "STATUS loading",
"STATUS running ...", "STATUS error <msg>".  VoiceBox may write
"PLAY <wav path>" lines on stdin; those files are mixed into the mic input,
so the model speaks them in the AI voice (the TTS-through-AI path).
"MONITOR 1" / "MONITOR 0" on stdin (or --monitor at launch) mirrors the
converted voice to the default speakers - the self-listen ("hear myself")
path while the AI owns the voice.
"PITCH <n>" on stdin (or --pitch at launch) transposes the voice going into
the model by n semitones - the usual way to reach characters far from your
own register (e.g. +12 for female voices).
"FX 1" / "FX 0" on stdin (or --fx at launch) switches the output routing:
instead of writing to the output device, converted blocks are streamed to
VoiceBox over a localhost socket (--fx-port, handshake = 4-byte LE sample
rate, then raw float32 mono), so the AI voice runs through VoiceBox's own
effect chain (pitch, echo, reverb, ...) before reaching the cable.
"TAP 1" / "TAP 0" on stdin (or --tap at launch) copies the converted voice
to that same socket while it KEEPS playing on the output device - VoiceBox's
recorder uses it to get the AI voice into a recording without re-routing it.
--selftest converts a few synthetic blocks and reports timing instead of
opening audio devices.
"""
import argparse
import sys


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pth", required=True, help="voice model .pth")
    ap.add_argument("--index", default="", help="matching .index file (optional)")
    ap.add_argument("--pitch", type=int, default=0, help="transpose in semitones")
    ap.add_argument("--index-rate", type=float, default=0.5)
    ap.add_argument("--block", type=float, default=0.35, help="block time (s)")
    ap.add_argument("--crossfade", type=float, default=0.05)
    ap.add_argument("--extra", type=float, default=0.5, help="context length (s)")
    ap.add_argument("--threshold", type=int, default=-45, help="noise gate dB")
    ap.add_argument("--f0method", default="rmvpe",
                    choices=["pm", "harvest", "crepe", "rmvpe"])
    ap.add_argument("--input-device", default="", help="substring, empty = default mic")
    ap.add_argument("--output-device", default="CABLE Input")
    ap.add_argument("--monitor", action="store_true",
                    help="also mirror the converted voice to the default "
                         "speakers (self-listen)")
    ap.add_argument("--fx-port", type=int, default=0,
                    help="VoiceBox effect-bridge port; converted audio is "
                         "streamed there while FX routing is on")
    ap.add_argument("--fx", action="store_true",
                    help="start with FX routing on (audio to --fx-port "
                         "instead of the output device)")
    ap.add_argument("--tap", action="store_true",
                    help="start with the recorder tap on (a copy of the "
                         "audio to --fx-port, output device unchanged)")
    ap.add_argument("--selftest", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    # Everything lives under this guard: rvc_for_realtime creates a
    # multiprocessing.Manager, whose spawned child re-imports this module.
    args = parse_args()
    sys.argv = sys.argv[:1]      # RVC's config.py parses argv at import time

    import os
    sys.path.insert(0, os.getcwd())          # RVC folder (we run with cwd there)

    print("STATUS loading", flush=True)
    import time
    from multiprocessing import Queue

    import librosa
    import numpy as np
    import sounddevice as sd
    import torch
    import torch.nn.functional as F
    import torchaudio.transforms as tat

    from rvc_for_realtime import RVC

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"STATUS device {device}", flush=True)

    def find_device(match, kind):
        if not match:
            return None
        key = "max_input_channels" if kind == "input" else "max_output_channels"
        for i, d in enumerate(sd.query_devices()):
            if match.lower() in d["name"].lower() and d[key] > 0:
                return i
        print(f"STATUS error no {kind} device matching '{match}'", flush=True)
        sys.exit(1)

    index_rate = args.index_rate if args.index else 0.0
    rvc = RVC(args.pitch, args.pth, args.index, index_rate,
              1, Queue(), Queue(), device)
    if not hasattr(rvc, "tgt_sr"):           # RVC() swallows its own exceptions
        print("STATUS error voice model failed to load (see log above)", flush=True)
        sys.exit(1)
    sr = rvc.tgt_sr

    # ---- buffers, exactly as gui_v1.start_vc() sets them up -----------------
    block_frame = int(args.block * sr)
    crossfade_frame = int(min(args.crossfade, args.block) * sr)
    sola_search_frame = int(0.01 * sr)
    extra_frame = int(args.extra * sr)
    zc = sr // 100
    span = extra_frame + crossfade_frame + sola_search_frame + block_frame
    total = int(np.ceil(span / zc) * zc)
    input_wav = np.zeros(total, dtype=np.float32)
    output_wav_cache = torch.zeros(total, device=device, dtype=torch.float32)
    pitch_cache = np.zeros(total // zc, dtype="int32")
    pitchf_cache = np.zeros(total // zc, dtype="float64")
    output_wav = torch.zeros(block_frame, device=device, dtype=torch.float32)
    sola_buffer = torch.zeros(crossfade_frame, device=device, dtype=torch.float32)
    fade_in = torch.linspace(0.0, 1.0, steps=crossfade_frame,
                             device=device, dtype=torch.float32)
    fade_out = 1 - fade_in
    resampler = tat.Resample(orig_freq=sr, new_freq=16000,
                             dtype=torch.float32).to(device)
    rate1 = block_frame / span
    rate2 = (crossfade_frame + sola_search_frame + block_frame) / span

    # ---- TTS injection ------------------------------------------------------
    # VoiceBox writes "PLAY <wav>" lines on our stdin; the samples are mixed
    # into the mic signal (after the noise gate) so the model converts them
    # like normal speech. Loading/resampling happens off the audio thread.
    import queue as _queue
    import threading

    tts_q = _queue.Queue()
    tts_buf = [np.zeros(0, dtype=np.float32)]

    # ---- self-listen --------------------------------------------------------
    # While the AI owns the voice, VoiceBox's own "hear myself" mirror carries
    # no voice (our converted audio goes straight to the cable), so we mirror
    # it to the default speakers ourselves when asked - at launch (--monitor)
    # or live via "MONITOR 1/0" on stdin.
    mon_q = _queue.Queue(maxsize=8)
    mon = {"stream": None}

    def set_monitor(on):
        if on and mon["stream"] is None:
            def mon_cb(outdata, frames, t, status):
                try:
                    outdata[:] = np.tile(mon_q.get_nowait(), (2, 1)).T
                except _queue.Empty:
                    outdata[:] = 0
            try:
                s = sd.OutputStream(channels=2, samplerate=sr,
                                    blocksize=block_frame, dtype="float32",
                                    callback=mon_cb)
                s.start()
                mon["stream"] = s
            except Exception as e:
                print(f"STATUS error monitor {e}", flush=True)
                return
        elif not on and mon["stream"] is not None:
            s, mon["stream"] = mon["stream"], None
            try:
                s.stop()
                s.close()
            except Exception:
                pass
            while not mon_q.empty():           # drop stale blocks
                try:
                    mon_q.get_nowait()
                except _queue.Empty:
                    break
        print(f"STATUS monitor {'on' if on else 'off'}", flush=True)

    # ---- FX routing (AI voice through VoiceBox's effect chain) --------------
    # While on, converted blocks go to VoiceBox over a localhost socket (it
    # runs them through pitch/echo/reverb and owns the cable); the output
    # device gets silence so the voice isn't heard doubled. A sender thread
    # keeps socket I/O out of the audio callback.
    # "tap" = VoiceBox is recording: it gets a COPY over the same bridge
    # while the output device keeps playing (ignored while FX is on - the
    # voice already flows through VoiceBox then).
    fx = {"on": args.fx, "tap": args.tap, "sock": None}
    fx_q = _queue.Queue(maxsize=8)

    def _fx_sender(sock):
        try:
            while True:
                sock.sendall(fx_q.get().tobytes())
        except Exception:
            if fx["sock"] is sock:       # bridge died: fall back to the
                fx["sock"] = None        # device (unless already replaced)
            try:
                sock.close()
            except Exception:
                pass

    def _fx_connect():
        if not args.fx_port:
            return
        import socket as _socket
        try:
            while not fx_q.empty():          # drop blocks from a dead bridge:
                try:                         # they are seconds-old audio
                    fx_q.get_nowait()
                except _queue.Empty:
                    break
            s = _socket.create_connection(("127.0.0.1", args.fx_port), timeout=3)
            s.setsockopt(_socket.IPPROTO_TCP, _socket.TCP_NODELAY, 1)
            s.sendall(int(sr).to_bytes(4, "little"))     # handshake: our rate
            fx["sock"] = s
            threading.Thread(target=_fx_sender, args=(s,), daemon=True).start()
        except Exception as e:
            print(f"STATUS error fx bridge {e}", flush=True)

    quit_ev = threading.Event()

    def _stdin_listener():
        try:
            piped = not sys.stdin.isatty()
        except Exception:
            piped = False
        try:
            for line in sys.stdin:
                line = line.strip()
                if line == "QUIT":
                    break
                if line.startswith("MONITOR"):
                    set_monitor(line.split()[-1] in ("1", "on"))
                    continue
                if line.startswith("FX"):
                    fx["on"] = line.split()[-1] in ("1", "on")
                    if fx["on"] and fx["sock"] is None:
                        _fx_connect()        # bridge died earlier: reconnect
                    print(f"STATUS fx {'on' if fx['on'] else 'off'}", flush=True)
                    continue
                if line.startswith("TAP"):
                    fx["tap"] = line.split()[-1] in ("1", "on")
                    if fx["tap"] and fx["sock"] is None:
                        _fx_connect()
                    print(f"STATUS tap {'on' if fx['tap'] else 'off'}",
                          flush=True)
                    continue
                if line.startswith("PITCH"):
                    # live transpose: RVC reads f0_up_key on every inference
                    try:
                        rvc.f0_up_key = int(float(line.split()[-1]))
                        print(f"STATUS pitch {rvc.f0_up_key}", flush=True)
                    except (ValueError, IndexError):
                        pass
                    continue
                if not line.startswith("PLAY "):
                    continue
                try:
                    wav, _ = librosa.load(line[5:].strip(), sr=sr, mono=True)
                    tts_q.put(np.asarray(wav, dtype=np.float32))
                except Exception as e:
                    print(f"STATUS error tts {e}", flush=True)
        except Exception:
            pass
        if piped:
            # QUIT, or the pipe closed because VoiceBox exited/crashed: stop
            # instead of feeding the cable (and holding the GPU) forever. A
            # normal exit also lets the Manager child shut down with us.
            quit_ev.set()

    out_gate = {"gain": 0.0, "hang": 0}      # see the end of process()

    def process(indata):
        """One stereo block in (block_frame, 2) -> converted mono block out.
        Port of gui_v1.audio_callback (noise gate + infer + SOLA crossfade)."""
        mono = librosa.to_mono(indata.T)
        if args.threshold > -60:             # simple noise gate
            rms = librosa.feature.rms(y=mono, frame_length=2048, hop_length=1024)
            db = librosa.amplitude_to_db(rms, ref=1.0)[0]
            for i, quiet in enumerate(db < args.threshold):
                if quiet:
                    mono[i * 1024:(i + 1) * 1024] = 0
        while not tts_q.empty():             # mix queued TTS into the mic
            tts_buf[0] = np.concatenate([tts_buf[0], tts_q.get_nowait()])
        if len(tts_buf[0]):
            n = min(len(mono), len(tts_buf[0]))
            mono[:n] += tts_buf[0][:n]
            tts_buf[0] = tts_buf[0][n:]
        heard = bool(np.any(mono))           # anything left after the gate?
        input_wav[:] = np.append(input_wav[block_frame:], mono)
        inp = torch.from_numpy(input_wav).to(device)
        res1 = resampler(inp)
        res2 = rvc.infer(res1, res1[-block_frame:].cpu().numpy(), rate1, rate2,
                         pitch_cache, pitchf_cache, args.f0method)
        output_wav_cache[-res2.shape[0]:] = res2
        infer_wav = output_wav_cache[-crossfade_frame - sola_search_frame - block_frame:]
        # SOLA alignment (from DDSP-SVC), verbatim from gui_v1
        cor_nom = F.conv1d(
            infer_wav[None, None, :crossfade_frame + sola_search_frame],
            sola_buffer[None, None, :])
        cor_den = torch.sqrt(F.conv1d(
            infer_wav[None, None, :crossfade_frame + sola_search_frame] ** 2,
            torch.ones(1, 1, crossfade_frame, device=device)) + 1e-8)
        sola_offset = int(torch.argmax(cor_nom[0, 0] / cor_den[0, 0]))
        output_wav[:] = infer_wav[sola_offset:sola_offset + block_frame]
        output_wav[:crossfade_frame] *= fade_in
        output_wav[:crossfade_frame] += sola_buffer[:]
        if sola_offset < sola_search_frame:
            sola_buffer[:] = infer_wav[-sola_search_frame - crossfade_frame + sola_offset:
                                       -sola_search_frame + sola_offset] * fade_out
        else:
            sola_buffer[:] = infer_wav[-crossfade_frame:] * fade_out
        out = output_wav.cpu().numpy()
        if args.threshold > -60:
            # output gate: some models (trained on noisy clips) answer pure
            # silence with a steady hiss. Silence in = silence out: stay
            # open one block past the last sound for the tail, then fade.
            out_gate["hang"] = 2 if heard else max(0, out_gate["hang"] - 1)
            target = 1.0 if out_gate["hang"] else 0.0
            if target != out_gate["gain"]:
                out[:crossfade_frame] *= np.linspace(
                    out_gate["gain"], target, crossfade_frame,
                    dtype=np.float32)
                if not target:
                    out[crossfade_frame:] = 0
                out_gate["gain"] = target
            elif not target:
                out[:] = 0
        return out

    if args.selftest:
        x = (0.3 * np.sin(2 * np.pi * 150 * np.arange(block_frame) / sr)
             ).astype(np.float32)
        stereo = np.stack([x, x], axis=1)
        worst = 0.0
        for i in range(4):                   # first block includes rmvpe load
            t0 = time.perf_counter()
            out = process(stereo)
            dt = time.perf_counter() - t0
            if i > 0:
                worst = max(worst, dt)
            print(f"selftest block {i}: {dt * 1000:.0f} ms, "
                  f"peak {float(np.abs(out).max()):.3f}", flush=True)
        verdict = "OK" if worst < args.block else "TOO SLOW - raise --block"
        print(f"STATUS selftest {verdict} "
              f"(worst {worst * 1000:.0f} ms vs block {args.block * 1000:.0f} ms)",
              flush=True)
        sys.exit(0)

    in_dev = find_device(args.input_device, "input")
    out_dev = find_device(args.output_device, "output")

    # First inference compiles CUDA kernels (~10 s); do it before the stream
    # opens so live audio starts clean instead of glitching through warm-up.
    print("STATUS warmup", flush=True)
    dummy = np.zeros((block_frame, 2), dtype=np.float32)
    for _ in range(2):
        process(dummy)

    def callback(indata, outdata, frames, times, status):
        try:
            out = process(indata)
            if fx["on"] and fx["sock"] is not None:
                outdata[:] = 0               # VoiceBox owns the cable now
                try:
                    fx_q.put_nowait(out.copy())
                except _queue.Full:
                    pass                     # bridge lagging: drop, never block
            else:
                outdata[:] = np.tile(out, (2, 1)).T
                if fx["tap"] and fx["sock"] is not None:
                    try:                     # recorder copy, cable unchanged
                        fx_q.put_nowait(out.copy())
                    except _queue.Full:
                        pass
            if mon["stream"] is not None:    # mirror to the self-listen stream
                try:
                    mon_q.put_nowait(out.copy())
                except _queue.Full:
                    pass
        except Exception as e:
            print(f"STATUS error {e}", flush=True)
            outdata[:] = 0

    if sys.stdin is not None:                # VoiceBox feeds TTS over stdin
        threading.Thread(target=_stdin_listener, daemon=True).start()
    if args.monitor:
        set_monitor(True)
    _fx_connect()

    print(f"STATUS running sr={sr} block={block_frame} device={device}", flush=True)
    try:
        with sd.Stream(device=(in_dev, out_dev), channels=2, callback=callback,
                       blocksize=block_frame, samplerate=sr,
                       dtype="float32") as stream:
            while not quit_ev.wait(1):
                if not stream.active:
                    # device unplugged / stream aborted: exit so VoiceBox's
                    # reader sees the death and unmutes its own voice path,
                    # instead of an "ON" worker silently carrying nothing
                    print("STATUS error audio stream stopped "
                          "(device removed?)", flush=True)
                    break
    except KeyboardInterrupt:
        pass
