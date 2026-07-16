"""Accessible push-to-talk voice assistant.

This file contains the entire desktop application.  The processing flow is:

1. The user starts and stops microphone recording from the Tkinter interface.
2. Microphone samples are collected and saved in memory as a WAV file.
3. The configured speech-to-text deployment converts the WAV file into text.
4. The configured GPT deployment creates a concise reply, using recent chat history.
5. The reply is displayed in the UI and spoken by the local Windows TTS engine.

Timing messages labelled ``[metrics]`` are printed to the terminal to make it
easy to identify whether recording preparation, transcription, GPT, or local
speech playback is the slowest stage.
"""

from __future__ import annotations

import io
import os
import queue
import threading
import httpx
from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import pyttsx3
import sounddevice as sd
import soundfile as sf
import tkinter as tk
from dotenv import load_dotenv
from openai import OpenAI
from tkinter import scrolledtext, ttk

import pythoncom

# Audio capture format. 16 kHz mono is a compact, speech-friendly WAV format.
SAMPLE_RATE = 16_000
CHANNELS = 1

# This instruction is always sent before the user conversation so replies stay
# brief and work well when read aloud by the local text-to-speech engine.
SYSTEM_PROMPT = (
    "You are a helpful voice assistant. Give concise, clear answers in plain "
    "language. Do not use markdown tables; your response will be read aloud."
)


@dataclass(frozen=True)
class Settings:
    """Configuration loaded once from environment variables or the ``.env`` file.

    ``frozen=True`` prevents application code from accidentally changing a
    connection or model setting after startup.
    """

    endpoint: str
    api_key: str
    api_version: str
    whisper_deployment: str
    gpt_deployment: str
    voice_rate: int

    @classmethod
    def from_environment(cls) -> "Settings":
        """Read required connection settings and optional voice/model settings.

        ``load_dotenv`` loads values from a local ``.env`` file into the process
        environment. The API key itself is never printed or written to the UI.
        """
        load_dotenv()
        # Fail early with a clear message instead of failing later during an API call.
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
    """Own the audio, AI-client, conversation-history, and local-speech work.

    The UI class calls this class for all non-visual work. Keeping this logic
    outside the UI makes the recording and model steps easier to understand and
    test independently.
    """

    def __init__(self, settings: Settings):
        """Create one reusable API client and initialise recording state."""
        self.settings = settings
        # A single client reuses HTTP connections instead of opening one per request.
        # ``verify=False`` is required by the configured gateway environment.
        self.client = OpenAI(
            base_url=settings.endpoint,
            api_key=settings.api_key,
            http_client=httpx.Client(verify=False),
        )
        # Each item is a {role, content} message retained for the next GPT request.
        self.history: list[dict[str, str]] = []
        # The sounddevice callback appends microphone blocks here while recording.
        self.frames: list = []
        # ``stream`` is set only while the microphone is active.
        self.stream: sd.InputStream | None = None
        # self.speaker = pyttsx3.init()
        # self.speaker.setProperty("rate", settings.voice_rate)
        # Prevent overlapping local TTS voices if two speak requests arrive together.
        self.speech_lock = threading.Lock()

    def start_recording(self) -> None:
        """Start collecting microphone audio blocks in a non-blocking callback."""
        # Stop an older reply before listening for a new question.
        self.stop_speaking()
        self.frames = []

        def callback(indata, _frames, _time, status):
            """Receive one microphone block from sounddevice's audio thread."""
            if status:
                # A status warning is ignored here so a transient device warning
                # does not crash the GUI. No block is added for that callback.
                return
            # Copy because sounddevice reuses its internal input buffer.
            self.frames.append(indata.copy())

        # Creating the stream does not record yet; ``start`` below activates it.
        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE, channels=CHANNELS, callback=callback, dtype="float32"
        )
        self.stream.start()

    def stop_recording(self) -> bytes:
        """Stop the microphone and return all captured audio as WAV bytes."""
        if not self.stream:
            raise RuntimeError("Recording has not started.")
        # Release the microphone device before doing slower processing work.
        self.stream.stop()
        self.stream.close()
        self.stream = None
        if not self.frames:
            raise RuntimeError("No audio was captured. Try again and check your microphone.")
        # Join individual microphone blocks into one NumPy audio array.
        audio = __import__("numpy").concatenate(self.frames, axis=0)
        # Write a standard PCM WAV into memory; no temporary audio file is created.
        buffer = io.BytesIO()
        sf.write(buffer, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        buffer.seek(0)
        return buffer.read()

    def transcribe(self, wav_data: bytes) -> str:
        """Send in-memory WAV audio to speech-to-text and return plain text."""
        audio = io.BytesIO(wav_data)
        # The API uses this filename to determine the uploaded audio type.
        audio.name = "speech.wav"
        started_at = perf_counter()
        result = self.client.audio.transcriptions.create(
            model=self.settings.whisper_deployment, file=audio
        )
        print(f"[metrics] Speech-to-text: {perf_counter() - started_at:.2f}s", flush=True)
        return result.text.strip()

    def respond(self, transcript: str) -> str:
        """Ask GPT for a reply using the system prompt and recent conversation."""
        # Retain only the ten newest history messages to limit prompt size and delay.
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *self.history[-10:]]
        messages.append({"role": "user", "content": transcript})
        started_at = perf_counter()
        result = self.client.chat.completions.create(
            model=self.settings.gpt_deployment, messages=messages, temperature=0.4
        )
        print(f"[metrics] LLM response: {perf_counter() - started_at:.2f}s", flush=True)
        answer = (result.choices[0].message.content or "I could not produce a response.").strip()
        # Save this completed exchange so the assistant has short-term context.
        self.history.extend([
            {"role": "user", "content": transcript},
            {"role": "assistant", "content": answer},
        ])
        return answer

    def speak(self, text: str, request_started_at: float | None = None) -> None:
        """Speak ``text`` in a background thread so the Tkinter UI stays responsive.

        ``request_started_at`` is supplied for a new response so the method can
        print the total time from stopping the recording to playback completion.
        It is omitted when the user selects Repeat.
        """
        def run() -> None:
            """Initialise and run pyttsx3 on its own COM-enabled thread."""
            started_at = perf_counter()
            # Windows COM must be initialised separately inside this worker thread.
            pythoncom.CoInitialize()
            engine = None
            try:
                with self.speech_lock:
                    # pyttsx3 uses the local operating-system voice, not a cloud TTS API.
                    engine = pyttsx3.init()
                    print(
                        f"[metrics] TTS engine startup: {perf_counter() - started_at:.2f}s",
                        flush=True,
                    )
                    engine.setProperty("rate", self.settings.voice_rate)
                    # Queue the answer, then block this worker until playback ends.
                    engine.say(text)
                    engine.runAndWait()
                    print(
                        f"[metrics] Text-to-speech playback: {perf_counter() - started_at:.2f}s",
                        flush=True,
                    )
                    if request_started_at is not None:
                        print(
                            f"[metrics] End-to-end voice response: "
                            f"{perf_counter() - request_started_at:.2f}s",
                            flush=True,
                        )
                        print("[metrics] === Voice chat ended ===\n", flush=True)
            except Exception as error:
                print(f"TTS error: {error}")
            finally:
                # Always release the local speech engine and COM resources.
                if engine is not None:
                    engine.stop()
                pythoncom.CoUninitialize()

        # A daemon thread ends automatically if the user closes the application.
        threading.Thread(target=run, daemon=True).start()

    def stop_speaking(self) -> None:
        """Stop active speech when a controllable shared TTS engine is configured.

        This is currently a placeholder because a new pyttsx3 engine is created
        inside each background thread. The UI keeps this method so a future shared
        engine implementation can support a real Stop button without UI changes.
        """
        # with self.speech_lock:
        #     self.speaker.stop()
        pass


class App(tk.Tk):
    """Tkinter desktop interface and safe bridge between worker threads and UI."""

    def __init__(self, assistant: VoiceAssistant):
        """Create widgets, keyboard shortcuts, and the worker-to-UI event queue."""
        super().__init__()
        self.assistant = assistant
        self.recording = False
        self.last_answer = ""
        # Worker threads place completed results here. Tkinter itself is updated
        # only by the main thread in ``_drain_events``.
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.title("Accessible Azure Voice Assistant")
        self.minsize(680, 500)
        self._build_ui()
        # Keyboard shortcuts provide an accessible alternative to clicking buttons.
        self.bind("<space>", lambda _event: self.toggle_recording())
        self.bind("r", lambda _event: self.repeat_response())
        self.bind("<Escape>", lambda _event: self.stop_speaking())
        self.bind("<Control-l>", lambda _event: self.clear_conversation())
        # Check the queue every 100 ms without blocking the interface.
        self.after(100, self._drain_events)

    def _build_ui(self) -> None:
        """Construct and lay out the status text, controls, and transcript panel."""
        # ``weight`` lets the transcript panel expand when the window is resized.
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
        """Start recording, or stop it and launch processing in a worker thread."""
        if self.recording:
            # Disable the record button until processing finishes to avoid two
            # simultaneous requests sharing the same microphone/audio state.
            self.recording = False
            self.record_button.configure(text="Record (Space)", state="disabled")
            self.status.set("Processing your speech…")
            # Network calls must not run on Tkinter's main UI thread.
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
        """Run WAV conversion, transcription, and GPT response outside the UI thread."""
        try:
            # This timestamp measures the full request after the user stops recording.
            request_started_at = perf_counter()
            print("\n[metrics] === Voice chat started ===", flush=True)
            audio_started_at = perf_counter()
            wav_data = self.assistant.stop_recording()
            print(
                f"[metrics] Audio preparation: {perf_counter() - audio_started_at:.2f}s",
                flush=True,
            )
            # Stage 1: convert spoken audio into text.
            user_text = self.assistant.transcribe(wav_data)
            if not user_text:
                raise RuntimeError("I could not hear speech. Please try again.")
            # Stage 2: use the text and recent history to create an answer.
            answer = self.assistant.respond(user_text)
            print(
                f"[metrics] Time until answer is ready: "
                f"{perf_counter() - request_started_at:.2f}s",
                flush=True,
            )
            # Queue work for the main UI thread. Do not call Tkinter widgets here.
            self.events.put(("answer", f"You: {user_text}\n\nAssistant: {answer}\n\n"))
            # Stage 3: ask the UI thread to start local speech playback.
            self.events.put(("speak", (answer, request_started_at)))
        except Exception as error:
            print(f"[metrics] === Voice chat ended with error: {error} ===\n", flush=True)
            self.events.put(("error", str(error)))

    def _drain_events(self) -> None:
        """Apply worker results to Tkinter widgets, then schedule the next check."""
        while not self.events.empty():
            kind, value = self.events.get()
            if kind == "answer":
                # Show the completed text before speech playback begins.
                self._append(value)
                self.last_answer = value.split("Assistant: ", 1)[-1].strip()
                self.status.set("Response ready. It is displayed and being spoken.")
                self.record_button.configure(state="normal")
            elif kind == "speak":
                # ``value`` contains the answer and the original timing timestamp.
                answer, request_started_at = value
                self.assistant.speak(answer, request_started_at)
            else:
                self._show_error(value)
                self.record_button.configure(state="normal")
        self.after(100, self._drain_events)

    def _append(self, text: str) -> None:
        """Append text to the read-only transcript box and scroll to the newest line."""
        # Temporarily enable the widget because it is normally protected from edits.
        self.transcript.configure(state="normal")
        self.transcript.insert(tk.END, text)
        self.transcript.see(tk.END)
        self.transcript.configure(state="disabled")

    def _show_error(self, message: str) -> None:
        """Show a recoverable error in both the status line and transcript panel."""
        self.status.set("Error: " + message)
        self._append("Error: " + message + "\n\n")

    def repeat_response(self) -> None:
        """Speak the most recent answer again without another model request."""
        if self.last_answer:
            self.assistant.speak(self.last_answer)
            self.status.set("Repeating the last response.")
        else:
            self.status.set("There is no response to repeat yet.")

    def stop_speaking(self) -> None:
        """Forward the Stop command to the speech component and update the UI."""
        self.assistant.stop_speaking()
        self.status.set("Speech stopped.")

    def clear_conversation(self) -> None:
        """Delete visible text and short-term GPT history for a new conversation."""
        self.assistant.history.clear()
        self.last_answer = ""
        self.transcript.configure(state="normal")
        self.transcript.delete("1.0", tk.END)
        self.transcript.configure(state="disabled")
        self.status.set("Conversation cleared. Ready.")


if __name__ == "__main__":
    try:
        # Load configuration, create the assistant and UI, then start Tkinter's loop.
        App(VoiceAssistant(Settings.from_environment())).mainloop()
    except Exception as exc:
        # Startup failures (for example missing .env settings) are shown in the terminal.
        raise SystemExit(f"Startup failed: {exc}") from exc
