let state = { phase: "idle", url: "", muted: false, message: "" };
let active;

function setState(phase, message = "") {
  state = { ...state, phase, message };
  chrome.runtime.sendMessage({ target: "popup", type: "changed", state }).catch(() => {});
}

function stopTracks(stream) {
  stream?.getTracks().forEach((track) => track.stop());
}

function release(run) {
  if (active !== run) return false;
  active = undefined;
  clearTimeout(run.timeout);
  stopTracks(run.tabStream);
  stopTracks(run.micStream);
  if (run.socket?.readyState < WebSocket.CLOSING) run.socket.close();
  run.playback?.close().catch(() => {});
  run.processing?.close().catch(() => {});
  return true;
}

function fail(run, message) {
  // the meetings service shows this message on the notes page as the reason the capture ended
  if (active === run && run.socket?.readyState === WebSocket.OPEN) run.socket.send(JSON.stringify({ error: message }));
  if (release(run)) setState("error", message);
}

function checkActive(run, stream) {
  if (active === run) return true;
  stopTracks(stream);
  return false;
}

async function start({ streamId, tabId, title, origin, deviceToken }) {
  const run = { tabId };
  active = run;
  state = { phase: "idle", muted: false, url: "", message: "" };
  setState("connecting");
  try {
    const tabStream = await navigator.mediaDevices.getUserMedia({
      audio: { mandatory: { chromeMediaSource: "tab", chromeMediaSourceId: streamId } },
      video: false,
    });
    if (!checkActive(run, tabStream)) return;
    run.tabStream = tabStream;
    tabStream.getAudioTracks()[0].addEventListener("ended", () => stop(run));

    // chrome redirects the captured tab's audio, so the tab is silent without this playback
    run.playback = new AudioContext();
    run.playback.createMediaStreamSource(tabStream).connect(run.playback.destination);
    await run.playback.resume();
    if (!checkActive(run)) return;

    let micStream;
    try {
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true },
      });
    } catch {
      throw new Error("Enable the microphone in the Aavaaz extension options.");
    }
    if (!checkActive(run, micStream)) return;
    run.micStream = micStream;
    micStream.getAudioTracks()[0].addEventListener("ended", () => {
      if (active === run) fail(run, "The microphone disconnected. Capture stopped.");
    });

    const processing = new AudioContext({ sampleRate: 16000 });
    run.processing = processing;
    await processing.audioWorklet.addModule("audio-worklet.js");
    await processing.resume();
    if (!checkActive(run)) return;
    const worklet = new AudioWorkletNode(processing, "meeting-audio", {
      channelCount: 1,
      channelCountMode: "explicit",
    });
    run.worklet = worklet;
    worklet.connect(processing.destination); // Its output is silent. Never play the microphone back.
    run.tabLevel = processing.createGain();
    run.micLevel = processing.createGain();
    run.tabLevel.gain.value = 0;
    run.micLevel.gain.value = 0;
    processing.createMediaStreamSource(tabStream).connect(run.tabLevel).connect(worklet);
    processing.createMediaStreamSource(micStream).connect(run.micLevel).connect(worklet);

    const target = new URL("/capture", origin);
    target.protocol = target.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(target);
    run.socket = socket;
    run.timeout = setTimeout(() => fail(run, "Aavaaz did not start transcription in time."), 110000);
    socket.onopen = () => socket.send(JSON.stringify({ token: deviceToken, title }));
    socket.onmessage = ({ data }) => {
      if (active !== run) return;
      const message = JSON.parse(data);
      if (message.type === "ready") {
        clearTimeout(run.timeout);
        state.url = message.url;
        run.tabLevel.gain.value = 0.5;
        run.micLevel.gain.value = state.muted ? 0 : 0.5;
        setState("live");
      } else if (message.type === "stopped" || message.type === "interrupted") {
        if (release(run)) setState("ended",
          message.type === "interrupted" ? "Capture ended early. Open the notes for the partial recap." : "");
      } else if (message.type === "error") {
        fail(run, message.message);
      }
    };
    socket.onerror = () => fail(run, "Could not connect to Aavaaz.");
    socket.onclose = () => fail(run, "Aavaaz disconnected. Open the notes for the partial recap.");
    worklet.port.onmessage = ({ data }) => {
      if (active !== run || socket.readyState !== WebSocket.OPEN) return;
      if (data === "flushed") {
        socket.send("stop");
      } else if (["live", "stopping"].includes(state.phase)) {
        if (socket.bufferedAmount > 1_000_000) {
          fail(run, "The connection could not keep up with the audio.");
        } else {
          socket.send(data);
        }
      }
    };
  } catch (error) {
    fail(run, error.message);
  }
}

function stop(run) {
  if (!run || active !== run || state.phase === "stopping") return;
  if (state.phase !== "live") {
    if (release(run)) setState("ended");
    return;
  }
  setState("stopping");
  run.tabLevel.gain.value = 0;
  run.micLevel.gain.value = 0;
  run.worklet.port.postMessage("flush");
  stopTracks(run.tabStream);
  stopTracks(run.micStream);
  // the meetings service keeps saving the transcript after this socket closes
  run.timeout = setTimeout(() => {
    if (release(run)) setState("ended", "Aavaaz is still finishing the transcript. Open the notes for the recap.");
  }, 50000);
}

chrome.runtime.onMessage.addListener((message, sender, reply) => {
  if (message.target !== "capture" || sender.id !== chrome.runtime.id) return false;
  if (message.type === "start") {
    if (active) {
      reply({ error: "A meeting capture is already active." });
      return false;
    }
    void start(message);
  } else if (message.type === "stop") {
    stop(active);
  } else if (message.type === "tab-closed" && active?.tabId === message.tabId) {
    stop(active);
  } else if (message.type === "mute" && state.phase === "live") {
    state.muted = !state.muted;
    active.micLevel.gain.value = state.muted ? 0 : 0.5;
    active.micStream.getAudioTracks()[0].enabled = !state.muted;
  }
  reply(state);
  return false;
});
