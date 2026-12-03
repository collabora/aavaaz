const find = (id) => document.getElementById(id);
const config = await chrome.storage.local.get(["origin", "deviceToken"]);
const paired = Boolean(config.origin && config.deviceToken);
let state = {};
let pending = false;

function render(next) {
  state = next;
  const { phase, message, url, muted } = state;
  const active = ["connecting", "live", "stopping"].includes(phase);
  find("start").hidden = !paired || active;
  find("stop").hidden = !active;
  find("stop").disabled = phase === "stopping";
  find("mute").hidden = phase !== "live";
  find("mute").textContent = muted ? "Unmute notes mic" : "Mute notes mic";
  find("mute").setAttribute("aria-pressed", String(Boolean(muted)));
  find("mute-help").hidden = phase !== "live";
  find("open").hidden = !url;
  find("status").textContent = message || {
    idle: paired ? "Open a meeting tab and start notes." : "Pair this browser with your Aavaaz account.",
    connecting: "Connecting to Aavaaz…",
    live: "Capturing this meeting",
    stopping: "Finishing transcription…",
    ended: "Capture ended",
  }[phase] || "";
}

async function send(type, data = {}) {
  return chrome.runtime.sendMessage({ target: "background", type, ...data });
}

async function command(type, data) {
  try {
    const result = await send(type, data);
    if (result.error) throw new Error(result.error);
    render(result);
  } catch (error) {
    find("status").textContent = error.message;
  }
}

find("start").onclick = async () => {
  if (pending) return;
  pending = true;
  find("start").disabled = true;
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    await command("start", { tabId: tab?.id });
  } finally {
    pending = false;
    find("start").disabled = false;
  }
};
find("stop").onclick = () => command("stop");
find("mute").onclick = () => command("mute");
find("open").onclick = () => chrome.tabs.create({ url: state.url });
find("settings").onclick = () => chrome.runtime.openOptionsPage();
find("meetings").hidden = !paired;
find("meetings").onclick = () => chrome.tabs.create({ url: new URL("/", config.origin).href });

chrome.runtime.onMessage.addListener((message) => {
  if (message.target === "popup" && message.type === "changed") render(message.state);
});
await command("status");
