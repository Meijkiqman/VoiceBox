"""Application wiring: build every component and run the window."""
import argparse
import threading

import sounddevice as sd

from .aivoice import AiVoice
from .audio import AudioEngine, LocalPlayer, Monitor, Recorder
from .controls import GlobalHotkeys
from .cues import Cues
from .harvester import Harvester
from .listener import Listener
from .log import get_logger, setup as log_setup
from .scenes import Scenes
from .soundboard import Board
from .state import State, load_settings, save_settings, settings_autosave
from .trainer import Trainer
from .translator import Translator
from .tts import TTSBank, piper_shutdown, prune_tts_cache
from .ui import run_ui

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="list audio devices and exit")
    args = ap.parse_args()
    if args.list:
        print(sd.query_devices()); return

    log_setup()                   # voicebox.log: what the status line can't hold
    log = get_logger("app")
    log.info("starting")
    state = State()
    state.restore(load_settings())
    stop_flag = threading.Event()
    engine = AudioEngine(state)
    engine.open()                 # failure lands in engine.error; UI still opens

    monitor = Monitor(state,
                      has_main_stream=lambda: engine.stream is not None)
    engine.monitor = monitor      # device switches hand the fallback over
    player = LocalPlayer(state)
    state.cues = Cues(state, player)
    board = Board(state, player, monitor)
    ai = AiVoice(state, monitor=monitor)
    tts = TTSBank(state, player, monitor, ai)
    tts.warm()                    # synthesize saved phrases in the background
    threading.Thread(target=prune_tts_cache, daemon=True).start()
    scenes = Scenes(state, ai, tts)
    translator = Translator(state, player=player, monitor=monitor, ai=ai,
                            voices_fn=lambda: tts.voice_names)
    translator.warm()             # preload models if the deps are installed
    if state.trans_auto:          # persisted TRANS chip: resume hands-free
        with state.lock:
            state.trans_auto = False   # toggle flips it back on cleanly
        translator.toggle_auto()
    harvester = Harvester(state)
    if state.harvest_on:               # persisted toggle: resume collecting
        harvester.start()
    trainer = Trainer(state, ai=ai, harvester=harvester)
    listener = Listener(state, translator, player=player)
    if state.listen_on:                # persisted toggle: resume listening
        listener.start()
    recorder = Recorder(state, ai=ai)
    hotkeys = GlobalHotkeys(state, board, ai=ai, scenes=scenes,
                            translator=translator, recorder=recorder)
    threading.Thread(target=settings_autosave, args=(state, stop_flag),
                     daemon=True).start()
    try:
        run_ui(state, stop_flag, engine.dev_line, engine.error, monitor,
               board, ai, tts, hotkeys, engine, recorder, scenes,
               translator, harvester, trainer, listener)
    except KeyboardInterrupt:
        pass
    finally:
        stop_flag.set()               # first: the autosave thread must not
                                      # interleave a write with the final save
        save_settings(state.snapshot())
        recorder.close()               # before the stream: flush what's queued
        listener.stop()
        harvester.stop()
        hotkeys.close()
        ai.close()
        monitor.close()
        player.close()
        engine.close()
        piper_shutdown()               # resident piper servers die with us
        log.info("stopped")
    print("stopped.")

