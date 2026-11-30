import threading
import time
import unittest

from app.voice_engine import VoiceEngine


class FakeSpeechEngine:
    def __init__(self, *, hold_speech=False):
        self.hold_speech = hold_speech
        self.condition = threading.Condition()
        self.spoken_texts = []
        self.finished_count = 0
        self.stop_count = 0
        self.busy = False
        self.iterations_left = 0

    def startLoop(self, use_driver_loop):
        self.assert_external_loop(use_driver_loop)

    def assert_external_loop(self, use_driver_loop):
        if use_driver_loop:
            raise AssertionError("Tests expect the non-blocking external loop.")

    def say(self, text):
        with self.condition:
            self.spoken_texts.append(text)
            self.busy = True
            self.iterations_left = 3
            self.condition.notify_all()

    def isBusy(self):
        with self.condition:
            return self.busy

    def iterate(self):
        with self.condition:
            if self.busy and not self.hold_speech:
                self.iterations_left -= 1
                if self.iterations_left == 0:
                    self.busy = False
                    self.finished_count += 1
                    self.condition.notify_all()

    def stop(self):
        with self.condition:
            self.stop_count += 1
            self.busy = False
            self.condition.notify_all()

    def endLoop(self):
        pass

    def wait_for_speeches(self, count, timeout=2):
        with self.condition:
            return self.condition.wait_for(
                lambda: len(self.spoken_texts) >= count,
                timeout=timeout,
            )

    def wait_for_finished(self, count, timeout=2):
        with self.condition:
            return self.condition.wait_for(
                lambda: self.finished_count >= count,
                timeout=timeout,
            )

    def wait_for_stop(self, timeout=2):
        with self.condition:
            return self.condition.wait_for(lambda: self.stop_count > 0, timeout=timeout)


class VoiceEngineTests(unittest.TestCase):
    def test_speaks_text_and_allows_manual_repeat(self):
        engine = FakeSpeechEngine()
        voice = VoiceEngine(engine_factory=lambda: engine)
        self.addCleanup(voice.close)

        self.assertTrue(voice.speak("HELLO", allow_repeat=True))
        self.assertTrue(engine.wait_for_speeches(1))
        self.assertTrue(engine.wait_for_finished(1))
        self.assertTrue(voice.speak("HELLO", allow_repeat=True))
        self.assertTrue(engine.wait_for_speeches(2))
        self.assertTrue(engine.wait_for_finished(2))
        self.assertEqual(engine.spoken_texts, ["HELLO", "HELLO"])

    def test_automatic_speech_skips_duplicate_predictions(self):
        engine = FakeSpeechEngine()
        voice = VoiceEngine(engine_factory=lambda: engine)
        self.addCleanup(voice.close)

        self.assertTrue(voice.speak("A"))
        self.assertTrue(engine.wait_for_speeches(1))
        self.assertTrue(engine.wait_for_finished(1))
        self.assertFalse(voice.speak("A"))
        self.assertEqual(engine.spoken_texts, ["A"])

    def test_stop_interrupts_active_speech(self):
        engine = FakeSpeechEngine(hold_speech=True)
        voice = VoiceEngine(engine_factory=lambda: engine)
        self.addCleanup(voice.close)

        self.assertTrue(voice.speak("HELLO"))
        self.assertTrue(engine.wait_for_speeches(1))
        self.assertTrue(voice.stop())
        self.assertTrue(engine.wait_for_stop())
        deadline = time.monotonic() + 2
        while voice.status != "Speech stopped." and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(voice.status, "Speech stopped.")

    def test_empty_text_does_not_initialize_tts(self):
        factory_calls = []
        voice = VoiceEngine(engine_factory=lambda: factory_calls.append(True))
        self.addCleanup(voice.close)

        self.assertFalse(voice.speak("   "))
        self.assertEqual(factory_calls, [])
        self.assertEqual(voice.status, "Enter text before speaking.")

    def test_initialization_errors_are_reported(self):
        def fail_initialization():
            raise RuntimeError("no audio device")

        voice = VoiceEngine(engine_factory=fail_initialization)
        self.addCleanup(voice.close)
        self.assertTrue(voice.speak("A"))

        deadline = time.monotonic() + 2
        while voice.error is None and time.monotonic() < deadline:
            time.sleep(0.01)

        self.assertEqual(voice.error, "Text-to-Speech unavailable: no audio device")


if __name__ == "__main__":
    unittest.main()
