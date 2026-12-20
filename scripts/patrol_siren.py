"""WS5 host-only sound for live warning events. No ROS or vehicle commands."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import time


RATE = 16000
MAX_AGE = .40


def tone_pcm():
    """Two quiet notes with 25 ms ramps, signed 16-bit little-endian mono."""
    note, fade = int(.23*RATE), int(.025*RATE)
    samples = []
    for hz in (620, 830):
        if samples:
            samples.extend([0]*int(.05*RATE))
        for i in range(note):
            gain = min(1., i/fade, (note-1-i)/fade)
            samples.append(round(3000*gain*math.sin(math.tau*hz*i/RATE)))
    return struct.pack(f"<{len(samples)}h", *samples)


def fresh(record, now):
    if not isinstance(record, dict):
        return False
    event, stamp = record.get("event"), record.get("monotonic")
    return (record.get("state") in ("watch", "active", "clear")
            and type(event) is int and event >= 0
            and type(stamp) in (float, int) and 0 <= stamp <= now <= stamp+MAX_AGE)


class Siren:
    """One short warning per increasing event ID, cancelled on loss or clear."""

    def __init__(self):
        self.player = None
        self.event = self.played = -1
        self.stamp = -1.
        self.disabled = False

    def close(self):
        player, self.player = self.player, None
        if player is not None and player.poll() is None:
            player.terminate()
            try:
                player.wait(timeout=.10)
            except subprocess.TimeoutExpired:
                player.kill()
                player.wait()

    def update(self, record, now):
        if self.player is not None:
            status = self.player.poll()
            if status is not None:
                self.player = None
                if status:
                    self.disabled = True
                    print("WS5 siren unavailable (aplay failed)", file=sys.stderr)
            elif now > self.stamp+MAX_AGE:
                self.close()
        if not fresh(record, now) or record["monotonic"] <= self.stamp or record["event"] < self.event:
            return
        event = record["event"]
        if event != self.event or record["state"] != "active":
            self.close()
        self.event, self.stamp = event, record["monotonic"]
        if record["state"] == "clear":
            self.played = event
        if self.disabled or record["state"] != "active" or event == self.played:
            return
        self.played = event
        try:
            # Pass an anonymous Linux memory file so a slow audio device cannot
            # block this loop on a pipe write or leave a recording on disk.
            with os.fdopen(os.memfd_create("ws5-tone"), "w+b") as source:
                source.write(tone_pcm())
                source.seek(0)
                self.player = subprocess.Popen(
                    ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(RATE)],
                    stdin=source)
        except OSError as error:
            self.disabled = True
            print(f"WS5 siren unavailable ({error})", file=sys.stderr)


def latest(stream):
    """Coalesce pending events and keep a partially written JSON line for later."""
    newest = None
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line.endswith(b"\n"):
            stream.seek(offset)
            return newest
        try:
            record = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if fresh(record, time.monotonic()) and (newest is None or
                (record["event"] >= newest["event"] and record["monotonic"] > newest["monotonic"])):
            newest = record


def listen(path, parent):
    siren = Siren()
    stream = None
    try:
        while os.getppid() == parent:
            if stream is None:
                try:
                    stream = path.open("rb")
                except FileNotFoundError:
                    time.sleep(.05)
                    continue
            record = latest(stream)
            if os.getppid() != parent:
                break
            siren.update(record, time.monotonic())
            time.sleep(.025)
    finally:
        siren.close()
        if stream is not None:
            stream.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("parent", type=int)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        listen(args.path, args.parent)
    except KeyboardInterrupt:
        pass
