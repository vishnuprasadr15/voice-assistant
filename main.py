"""Accessible push-to-talk Azure voice assistant."""

from __future__ import annotations

import io
import os
import queue
import threading
import httpx
from dataclasses import dataclass
from typing import Callable

import pyttsx3
import sounddevice as sd
import soundfile as sf
import tkinter as tk
from dotenv import load_dotenv
from openai import OpenAI
from tkinter import scrolledtext, ttk

import pythoncom

SAMPLE_RATE = 16_000
CHANNELS = 1
SYSTEM_PROMPT = (
    "You are a helpful voice assistant. Give concise, clear answers in plain "
    "language. Do not use markdown tables; your response will be read aloud."
)


@dataclass(frozen=True)
class Settings:
    endpoint: str
    api_key: str
    api_version: str
    whisper_deployment: str
    gpt_deployment: str
    voice_rate: int

    @classmethod
    def from_environment(cls) -> "Settings":
        load_dotenv()
        required = ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY")
        missing = [name for name in required if not os.getenv(name)]
        if missing:
            raise RuntimeError("Missing required configuration: " + ", ".join(missing))
        return cls(
            endpoint=os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/"),
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
            whisper_deployment=os.getenv("AZURE_WHISPER_DEPLOYMENT", "genailab-maas-whisper"),
            gpt_deployment=os.getenv("AZURE_GPT_DEPLOYMENT", "genailab-maas-gpt-4o"),
            voice_rate=int(os.getenv("VOICE_RATE", "175")),
        )


class VoiceAssistant:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = OpenAI(
            base_url=settings.endpoint,
            api_key=settings.api_key,
            http_client=httpx.Client(verify=False),
        )
        self.history: list[dict[str, str]] = []
        self.frames: list = []
        self.stream: sd.InputStream | None = None
        # self.speaker = pyttsx3.init()
        # self.speaker.setProperty("rate", settings.voice_rate)
        self.speech_lock = threading.Lock()

    def start_recording(self) -> None:
        self.stop_speaking()
        self.frames = []

        def callback(indata, _frames, _time, status):
            if status:
                return
            self.frames.append(indata.copy())

        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=CHANNELS, callback=callback, dtype="float32"
        )
        self.stream.start()

    def stop_recording(self) -> bytes:
        if not self.stream:
            raise RuntimeError("Recording has not started.")
        self.stream.stop()
        self.stream.close()
        self.stream = None
        if not self.frames:
            raise RuntimeError("No audio was captured. Try again and check your microphone.")
        audio = __import__("numpy").concatenate(self.frames, axis=0)
        buffer = io.BytesIO()
        sf.write(buffer, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        buffer.seek(0)
        return buffer.read()

    def transcribe(self, wav_data: bytes) -> str:
        audio = io.BytesIO(wav_data)
        audio.name = "speech.wav"
        result = self.client.audio.transcriptions.create(
            model=self.settings.whisper_deployment, file=audio
        )
        return result.text.strip()

    def respond(self, transcript: str) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *self.history[-10:]]
        messages.append({"role": "user", "content": transcript})
        result = self.client.chat.completions.create(
            model=self.settings.gpt_deployment, messages=messages, temperature=0.4
        )
        answer = (result.choices[0].message.content or "I could not produce a response.").strip()
        self.history.extend([
            {"role": "user", "content": transcript},
            {"role": "assistant", "content": answer},
        ])
        return answer

    def speak(self, text: str) -> None:
        def run() -> None:
            pythoncom.CoInitialize()
            engine = None
            try:
                with self.speech_lock:
                    engine = pyttsx3.init()
                    engine.setProperty("rate", self.settings.voice_rate)
                    engine.say(text)
                    engine.runAndWait()
            except Exception as error:
                print(f"TTS error: {error}")
            finally:
                if engine is not None:
                    engine.stop()
                pythoncom.CoUninitialize()

        threading.Thread(target=run, daemon=True).start()

    def stop_speaking(self) -> None:
        # with self.speech_lock:
        #     self.speaker.stop()
        pass


class App(tk.Tk):
    def __init__(self, assistant: VoiceAssistant):
        super().__init__()
        self.assistant = assistant
        self.recording = False
        self.last_answer = ""
        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        self.title("Accessible Azure Voice Assistant")
        self.minsize(680, 500)
        self._build_ui()
        self.bind("<space>", lambda _event: self.toggle_recording())
        self.bind("r", lambda _event: self.repeat_response())
        self.bind("<Escape>", lambda _event: self.stop_speaking())
        self.bind("<Control-l>", lambda _event: self.clear_conversation())
        self.after(100, self._drain_events)

    def _build_ui(self) -> None:
        frame = ttk.Frame(self, padding=20)
        frame.grid(sticky="nsew")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(3, weight=1)
        ttk.Label(frame, text="Azure Voice Assistant", font=("Segoe UI", 18, "bold")).grid(sticky="w")
        self.status = tk.StringVar(value="Ready. Press Space or select Record to begin.")
        ttk.Label(frame, textvariable=self.status, wraplength=620).grid(row=1, sticky="ew", pady=(8, 12))
        controls = ttk.Frame(frame)
        controls.grid(row=2, sticky="w", pady=(0, 12))
        self.record_button = ttk.Button(controls, text="Record (Space)", command=self.toggle_recording)
        self.record_button.grid(row=0, column=0, padx=(0, 8))
        ttk.Button(controls, text="Repeat (R)", command=self.repeat_response).grid(row=0, column=1, padx=8)
        ttk.Button(controls, text="Stop speech (Esc)", command=self.stop_speaking).grid(row=0, column=2, padx=8)
        ttk.Button(controls, text="Clear (Ctrl+L)", command=self.clear_conversation).grid(row=0, column=3, padx=8)
        self.transcript = scrolledtext.ScrolledText(frame, wrap=tk.WORD, font=("Segoe UI", 12), state="disabled")
        self.transcript.grid(row=3, sticky="nsew")

    def toggle_recording(self) -> None:
        if self.recording:
            self.recording = False
            self.record_button.configure(text="Record (Space)", state="disabled")
            self.status.set("Processing your speech…")
            threading.Thread(target=self._process_recording, daemon=True).start()
        else:
            try:
                self.assistant.start_recording()
                self.recording = True
                self.record_button.configure(text="Stop recording (Space)")
                self.status.set("Recording. Press Space or select Stop recording when you finish.")
            except Exception as error:
                self._show_error(str(error))

    def _process_recording(self) -> None:
        try:
            wav_data = self.assistant.stop_recording()
            user_text = self.assistant.transcribe(wav_data)
            if not user_text:
                raise RuntimeError("I could not hear speech. Please try again.")
            answer = self.assistant.respond(user_text)
            self.events.put(("answer", f"You: {user_text}\n\nAssistant: {answer}\n\n"))
            self.events.put(("speak", answer))
        except Exception as error:
            self.events.put(("error", str(error)))

    def _drain_events(self) -> None:
        while not self.events.empty():
            kind, value = self.events.get()
            if kind == "answer":
                self._append(value)
                self.last_answer = value.split("Assistant: ", 1)[-1].strip()
                self.status.set("Response ready. It is displayed and being spoken.")
                self.record_button.configure(state="normal")
            elif kind == "speak":
                self.assistant.speak(value)
            else:
                self._show_error(value)
                self.record_button.configure(state="normal")
        self.after(100, self._drain_events)

    def _append(self, text: str) -> None:
        self.transcript.configure(state="normal")
        self.transcript.insert(tk.END, text)
        self.transcript.see(tk.END)
        self.transcript.configure(state="disabled")

    def _show_error(self, message: str) -> None:
        self.status.set("Error: " + message)
        self._append("Error: " + message + "\n\n")

    def repeat_response(self) -> None:
        if self.last_answer:
            self.assistant.speak(self.last_answer)
            self.status.set("Repeating the last response.")
        else:
            self.status.set("There is no response to repeat yet.")

    def stop_speaking(self) -> None:
        self.assistant.stop_speaking()
        self.status.set("Speech stopped.")

    def clear_conversation(self) -> None:
        self.assistant.history.clear()
        self.last_answer = ""
        self.transcript.configure(state="normal")
        self.transcript.delete("1.0", tk.END)
        self.transcript.configure(state="disabled")
        self.status.set("Conversation cleared. Ready.")


if __name__ == "__main__":
    try:
        App(VoiceAssistant(Settings.from_environment())).mainloop()
    except Exception as exc:
        raise SystemExit(f"Startup failed: {exc}") from exc
