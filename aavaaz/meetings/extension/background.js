let creatingDocument;
let openedNotes;

async function documentExists() {
  return (await chrome.runtime.getContexts({
    contextTypes: ["OFFSCREEN_DOCUMENT"],
    documentUrls: [chrome.runtime.getURL("capture.html")],
  })).length > 0;
}

async function createDocument() {
  if (await documentExists()) return;
  if (!creatingDocument) {
    creatingDocument = chrome.offscreen.createDocument({
      url: "capture.html",
      reasons: ["USER_MEDIA"],
      justification: "Keep the user-approved meeting audio and microphone active while the toolbar is closed.",
    }).finally(() => { creatingDocument = undefined; });
  }
  await creatingDocument;
}

async function status() {
  if (await documentExists()) return chrome.runtime.sendMessage({ target: "capture", type: "status" });
  return { phase: "idle" };
}

async function start(tabId) {
  const config = await chrome.storage.local.get(["origin", "deviceToken"]);
  if (!config.origin || !config.deviceToken) throw new Error("Pair this extension with Aavaaz first.");
  const tab = await chrome.tabs.get(tabId);
  if (!tab.active || !tab.url || !/^https?:/.test(tab.url)) {
    throw new Error("Open your meeting tab before starting notes.");
  }
  const current = await status();
  if (["connecting", "live", "stopping"].includes(current.phase)) {
    throw new Error("A meeting capture is already active.");
  }
  await createDocument();
  const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tabId });
  return chrome.runtime.sendMessage({
    target: "capture",
    type: "start",
    streamId,
    tabId,
    title: `Meeting, ${new Date().toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}`,
    ...config,
  });
}

chrome.runtime.onMessage.addListener((message, sender, reply) => {
  if (sender.id !== chrome.runtime.id) return false;
  if (message.target === "popup" && sender.url === chrome.runtime.getURL("capture.html")) {
    const phase = message.state?.phase;
    if (phase === "live" && message.state.url !== openedNotes) {
      openedNotes = message.state.url;
      void chrome.tabs.create({ url: openedNotes });
    }
    if (phase === "live") {
      void chrome.action.setBadgeBackgroundColor({ color: "#a52b32" });
      void chrome.action.setBadgeText({ text: "REC" });
    } else {
      void chrome.action.setBadgeText({ text: "" });
    }
    return false;
  }
  if (message.target !== "background") return false;
  let result;
  if (message.type === "start") result = start(message.tabId);
  else if (message.type === "status") result = status();
  else result = chrome.runtime.sendMessage({ ...message, target: "capture" });
  result.then(reply, (error) => reply({ error: error.message }));
  return true;
});

chrome.tabs.onRemoved.addListener(async (tabId) => {
  if (!(await documentExists())) return;
  try {
    await chrome.runtime.sendMessage({ target: "capture", type: "tab-closed", tabId });
  } catch {
    // The capture document may have closed as well.
  }
});
