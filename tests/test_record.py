"""Voiceline recording: AI-voice tap, output folder, hotkey, RECORDER card."""
import sys
import tempfile
import threading
import types
from pathlib import Path

from _common import check, finish

import numpy as np
import voicebox

voicebox.soundboard.load_clips = lambda: ([], [])
tmp = Path(tempfile.mkdtemp())


class FakeWav:
    instances = []

    def __init__(self, path, mode="w", samplerate=None, channels=None,
                 subtype=None):
        self.path = Path(path)
        self.blocks = []
        self.closed = False
        FakeWav.instances.append(self)

    def write(self, block):
        self.blocks.append(np.asarray(block).copy())

    def close(self):
        self.closed = True

    def audio(self):
        return np.concatenate([b.ravel() for b in self.blocks])


voicebox.audio.sf = types.SimpleNamespace(SoundFile=FakeWav)


class FakeFeed:
    """AiFeed stand-in: a constant 'converted voice' level."""

    def __init__(self, level=0.5):
        self.level, self.reads, self.clears = level, 0, 0

    def read(self, n):
        self.reads += 1
        return np.full(n, self.level, dtype=np.float32)

    def clear(self):
        self.clears += 1


class FakeAi:
    def __init__(self):
        self.taps = []

    def set_tap(self, on):
        self.taps.append(on)


frames = voicebox.BLOCKSIZE
silent = np.zeros((frames, 1), dtype=np.float32)
out = np.zeros((frames, 1), dtype=np.float32)


def run(state, n=4):
    cb = voicebox.make_callback(state)
    peak = 0.0
    for _ in range(n):
        cb(silent, out, frames, None, None)
        peak = max(peak, float(np.abs(out).max()))
    return peak


# ------------------------------------------- AI voice lands in the recording
state = voicebox.State()
state.ai_feed = FakeFeed(0.5)
state.ai_mute, state.ai_fx = True, False      # worker owns the cable
ai = FakeAi()
rec = voicebox.Recorder(state, folder=tmp / "default", ai=ai)
rec.start()
check("start asks the worker for a tap", ai.taps == [True])
cable_peak = run(state)
rec.stop()
rec._thread.join(2)
wav = FakeWav.instances[-1]
check("stop releases the tap", ai.taps == [True, False])
check("recording holds the AI voice with AI FX off",
      abs(float(wav.audio().max()) - 0.5) < 1e-3)
check("the cable is NOT doubled by the tap", cable_peak < 1e-6)
check("wav closed", wav.closed)

# monitor mirror must not carry the tap (the worker mirrors its own voice)
import queue
state.monitor_q = queue.Queue()
rec.start()
run(state, 2)
rec.stop()
rec._thread.join(2)
mon_peak = max(float(np.abs(state.monitor_q.get_nowait()).max())
               for _ in range(2))
check("self-listen mirror stays free of the tapped voice", mon_peak < 1e-6)
state.monitor_q = None

# not recording: the tap feed is left alone
feed = state.ai_feed
before = feed.reads
run(state, 2)
check("feed untouched while not recording", feed.reads == before)

# AI FX on: voice already flows through the chain - read once, not twice
state.ai_fx = True
rec.start()
before = feed.reads
run(state, 3)
rec.stop()
rec._thread.join(2)
check("AI FX routing reads the bridge once per block",
      feed.reads - before == 3)
check("AI FX recording still holds the voice",
      float(np.abs(FakeWav.instances[-1].audio()).max()) > 0.1)

# plain mic (no AI): unchanged
state2 = voicebox.State()
rec2 = voicebox.Recorder(state2, folder=tmp / "default")
rec2.start()
cb = voicebox.make_callback(state2)
loud = np.full((frames, 1), 0.25, dtype=np.float32)
for _ in range(4):
    cb(loud, out, frames, None, None)
rec2.stop()
rec2._thread.join(2)
check("plain mic recording still works without an AI",
      float(np.abs(FakeWav.instances[-1].audio()).max()) > 0.05)

# ------------------------------------------------- AiVoice.set_tap + --tap


class FakeStdin:
    def __init__(self):
        self.lines = []

    def write(self, s):
        self.lines.append(s)

    def flush(self):
        pass


st = voicebox.State()
av = voicebox.AiVoice(st, rvc_dir=tmp / "no_rvc")
av.feed = FakeFeed()
av.proc = types.SimpleNamespace(stdin=FakeStdin())
av.set_tap(True)
av.set_tap(False)
check("set_tap writes TAP commands to the worker",
      av.proc.stdin.lines == ["TAP 1\n", "TAP 0\n"])
check("set_tap clears the bridge buffer", av.feed.clears == 2)
st.ai_fx = True
av.set_tap(True)
check("set_tap leaves live AI-FX audio in the buffer", av.feed.clears == 2)
av.proc = None
av.set_tap(True)                               # no worker: must not raise
check("set_tap without a worker is a no-op", True)

launched = []
real_popen = voicebox.aivoice.subprocess.Popen


def fake_popen(cmd, **kw):
    launched.append(cmd)
    raise OSError("not launching in tests")


voicebox.aivoice.subprocess.Popen = fake_popen
try:
    st = voicebox.State()
    av = voicebox.AiVoice(st, rvc_dir=tmp / "no_rvc")
    av.voices = [tmp / "voice.pth"]
    av.feed = types.SimpleNamespace(port=5555, clear=lambda: None)
    av.start()
    check("no --tap when nothing is recording", "--tap" not in launched[-1])
    av.proc = None
    st.record_q = queue.Queue()
    av.start()
    check("worker started mid-recording launches with --tap",
          "--tap" in launched[-1])
finally:
    voicebox.aivoice.subprocess.Popen = real_popen

worker_src = (Path(voicebox.__file__).parent.parent
              / "rvc_worker.py").read_text(encoding="utf-8")
check("worker knows the TAP command and flag",
      'line.startswith("TAP")' in worker_src and '"--tap"' in worker_src)

# ----------------------------------------------------------- output folder
state = voicebox.State()
rec = voicebox.Recorder(state, folder=tmp / "default")
check("default folder used when none chosen",
      rec.out_dir() == tmp / "default")
target = tmp / "takes" / "session one"
rec._ask_folder = lambda: str(target)
rec.choose_folder()
for _ in range(200):
    if state.record_dir:
        break
    threading.Event().wait(0.01)
check("picker result becomes the output folder",
      state.record_dir == str(target) and rec.out_dir() == target)
rec.start()
rec.stop()
rec._thread.join(2)
check("recording lands in the chosen folder (created on demand)",
      FakeWav.instances[-1].path.parent == target and target.is_dir())

rec._ask_folder = lambda: ""                   # dialog cancelled
rec.choose_folder()
threading.Event().wait(0.1)
check("cancelling the picker keeps the folder", rec.out_dir() == target)

check("folder label is cut to fit a row",
      len(rec.folder_label(22)) <= 22
      and rec.folder_label(22).endswith("one"))

snap = state.snapshot()
check("output folder is persisted", snap.get("record_dir") == str(target))
fresh = voicebox.State()
fresh.restore(snap) if hasattr(fresh, "restore") else fresh.load(snap)
check("output folder restores", fresh.record_dir == str(target))

# ------------------------------------------------------------------ hotkey


class FakeKeyboard(types.ModuleType):
    def __init__(self):
        super().__init__("keyboard")
        self.hotkeys = {}

    def add_hotkey(self, combo, fn, **kw):
        self.hotkeys[combo] = fn
        return combo

    def remove_hotkey(self, h):
        self.hotkeys.pop(h, None)


fake = FakeKeyboard()
sys.modules["keyboard"] = fake
check("record has a default binding",
      voicebox.config.DEFAULT_CONTROLS["global"].get("record") == "ctrl+alt+r")
state = voicebox.State()
rec = voicebox.Recorder(state, folder=tmp / "hk")
hk = voicebox.GlobalHotkeys(state, voicebox.Board(state),
                            {"global": {"record": "ctrl+alt+r"}},
                            recorder=rec)
check("record hotkey registered", "ctrl+alt+r" in fake.hotkeys)
fake.hotkeys["ctrl+alt+r"]()
for _ in range(200):
    if rec.on:
        break
    threading.Event().wait(0.01)
check("record hotkey starts a take", rec.on)
fake.hotkeys["ctrl+alt+r"]()
for _ in range(200):
    if not rec.on:
        break
    threading.Event().wait(0.01)
check("record hotkey stops it again", not rec.on)

# -------------------------------------------------------------------- menu
menu = voicebox.Menu(state, threading.Event(), recorder=rec)
labels = [it.label for it in menu.items]
check("menu has the folder row next to the record row",
      "Record folder" in labels
      and labels.index("Record folder") == labels.index("Record output") + 1)
row = menu.items[labels.index("Record folder")]
picked = []
rec.choose_folder = lambda: picked.append(1)
row = voicebox.Menu(state, threading.Event(), recorder=rec).items[
    labels.index("Record folder")]
row.select()
check("folder row opens the picker", picked == [1])
check("folder row shows the current folder",
      row.value_fn().endswith("hk"))

finish()
